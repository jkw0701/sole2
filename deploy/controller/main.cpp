// sole_ctrl: stands the G1 (29 joints) up and walks it with an exported policy.
//
//   sole_ctrl MODEL_DIR --network eth0 [--speed 0.7] [--log FOLDER] [--flat]
//
// Remote control, or the key in this terminal:
//   L2+Up   f   stand up within 3 s
//   R1+X    c   walk; left stick: forward, back, sideways; right stick: turn
//   L2+B    p   go limp (motors only damp); L1+A does the same
//
// Three loops: 500 times a second the motors get the last target (`drive`), 50 times a second
// the policy sets a new one (`think`), and 10 times a second map_node.py sends a map. The robot
// goes limp by itself if it tilts by more than 1 rad, if its data stop for 50 ms, if the policy
// is 60 ms late or if something that is not a number turns up. Without a new map for 0.3 s it
// stands and waits. `--flat` walks without a map, on flat ground only.
#include <termios.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <thread>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "brain.hpp"
#include "crc.hpp"
#include "dds.hpp"
#include "link.hpp"

using namespace std::chrono_literals;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double STAND_SECONDS = 3.0, LARGEST_TILT = 1.0, MAP_TOO_OLD = 0.3;
constexpr auto SILENCE = 50ms, POLICY_LATE = 60ms;
constexpr float DAMPING = 3.0f;
// Backward and sideways speed (m/s) and turning rate (rad/s) at full stick, as in training.
constexpr float BACK = 0.5f, SIDE = 0.4f, TURN = 1.0f, DEAD_ZONE = 0.1f;

const char* const MOTORS[sole::JOINTS] = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
    "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint",
    "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint"};

// Stiff gains for standing up, by motor: legs, waist, arms.
float standKp(int j) {
  static const float leg[] = {100, 100, 100, 150, 40, 40};
  return j < 12 ? leg[j % 6] : j < 15 ? 200 : 40;
}
float standKd(int j) {
  static const float leg[] = {2, 2, 2, 4, 2, 2};
  return j < 12 ? leg[j % 6] : j < 15 ? 5 : 10;
}

enum class Mode : int32_t { LIMP, STAND, WALK };
const char* name(Mode m) {
  return m == Mode::LIMP ? "limp" : m == Mode::STAND ? "standing" : "walking";
}

struct Remote {
  enum Key { R1, L1, START, SELECT, R2, L2, F1, F2, A, B, X, Y, UP, RIGHT, DOWN, LEFT };
  uint16_t keys = 0;
  float lx = 0, ly = 0, rx = 0;

  explicit Remote(const std::array<uint8_t, 40>& raw) {
    std::memcpy(&keys, &raw[2], 2);
    std::memcpy(&lx, &raw[4], 4);
    std::memcpy(&rx, &raw[8], 4);
    std::memcpy(&ly, &raw[20], 4);
    for (float* v : {&lx, &ly, &rx}) {
      if (!std::isfinite(*v) || std::abs(*v) < DEAD_ZONE) *v = 0;
      *v = std::clamp(*v, -1.0f, 1.0f);
    }
    // In a corner both directions would be at full speed: walking back and sideways like that,
    // one robot in seven falls within 20 s even on a flat floor.
    const float size = std::max(1.0f, std::hypot(lx, ly));
    lx /= size, ly /= size;
    // Nor did the policy practise to turn while it goes sideways: with both sticks at the end one
    // robot in fourteen falls within 20 s on a flat floor, at this limit one in 320.
    const float both = std::max(1.0f, std::abs(lx) + std::abs(rx));
    lx /= both, rx /= both;
  }
  bool held(Key a, Key b) const { return (keys >> a & 1) && (keys >> b & 1); }
};

double now() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// One line of the log per policy step; deploy/read_log.py reads it.
struct Record {
  double time, moved[4];
  int32_t mode;
  float map_age, command[3], quat[4], gyro[3], q[sole::JOINTS], dq[sole::JOINTS],
      tau[sole::JOINTS], target[sole::JOINTS], loads[2], lookups[sole::LOOKUPS], hottest, late;
};
static_assert(sizeof(Record) == 600);

// Every message of the robot, for fitting models to it; also read by deploy/read_log.py.
struct Raw {
  double time;
  float quat[4], gyro[3], accel[3], q[sole::JOINTS], dq[sole::JOINTS], tau[sole::JOINTS];
  uint32_t tick;
};
static_assert(sizeof(Raw) == 400);

struct Options {
  std::string model, network, log;
  float speed = 0.7f;
  bool flat = false;
};

std::atomic<bool> interrupted{false};

class Walker {
 public:
  explicit Walker(const Options& options) : options_(options), brain_(options.model) {
    for (int j = 0; j < sole::JOINTS; ++j) {
      if (brain_.joints[j] != MOTORS[j])
        throw std::runtime_error("robot.json lists the joints in another order than the motors");
    }
    if (options.speed <= 0 || options.speed > 1)
      throw std::runtime_error("the policy was trained for speeds up to 1 m/s");
    if (!options.log.empty()) {
      std::filesystem::create_directories(options.log);
      char stamp[32];
      const std::time_t t = std::time(nullptr);
      std::strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", std::localtime(&t));
      const std::string base = options.log + "/" + stamp;
      steps_.open(base + ".steps", std::ios::binary);
      maps_.open(base + ".maps", std::ios::binary);
      raw_.open(base + ".raw", std::ios::binary);
      if (!steps_ || !maps_ || !raw_) throw std::runtime_error("cannot write to " + options.log);
      std::cout << "logging to " << base << ".steps, .maps and .raw\n";
    }
  }

  void connect() {
    sole::join(options_.network);
    // Two programs that command the motors at once would fight each other.
    std::atomic<int> others{0};
    unitree::robot::ChannelSubscriber<LowCmd_> spy("rt/lowcmd");
    spy.InitChannel([&](const void*) { ++others; }, 1);
    state_.reset(new unitree::robot::ChannelSubscriber<LowState_>("rt/lowstate"));
    state_->InitChannel([this](const void* m) { hear(*static_cast<const LowState_*>(m)); }, 1);
    for (int k = 0; !heard() && !interrupted; ++k) {
      if (k % 20 == 0) std::cout << "waiting for the robot on " << options_.network << "\n";
      std::this_thread::sleep_for(100ms);
    }
    if (interrupted) return;
    std::this_thread::sleep_for(1s);
    if (others > 0) throw std::runtime_error("another program is sending motor commands");
    spy.CloseChannel();
    const int type = last_.mode_machine();
    if (type != 0 && type != brain_.machine_type) {  // 0 in the simulator
      throw std::runtime_error("this robot has machine type " + std::to_string(type) +
                               ", but the policy is for type " +
                               std::to_string(brain_.machine_type));
    }
    if (type != 0) {
      unitree::robot::b2::MotionSwitcherClient switcher;
      switcher.SetTimeout(2.0f);
      switcher.Init();
      std::string form, running;
      if (switcher.CheckMode(form, running) == 0 && !running.empty())
        throw std::runtime_error("the built-in controller '" + running +
                                 "' is running; stop it with L2+R2 first");
    }
    command_.reset(new unitree::robot::ChannelPublisher<LowCmd_>("rt/lowcmd"));
    command_->InitChannel();
  }

  void run() {
    if (interrupted) return;
    from_ = joints();
    std::thread drive([this] { this->drive(); }), think([this] { this->think(); });
    sched_param priority{};
    priority.sched_priority = 80;
    if (pthread_setschedparam(drive.native_handle(), SCHED_FIFO, &priority) != 0)
      std::cout << "no real-time priority (run with sudo to get it)\n";
    std::cout << "ready: f stand up, c walk, p go limp, ctrl-c quit\n";
    watchKeys();
    {
      std::lock_guard lock(mutex_);
      go(Mode::LIMP, "quitting");
    }
    std::this_thread::sleep_for(1500ms);  // damp until the robot has sunk down
    running_ = false;
    drive.join();
    think.join();
  }

 private:
  // --- Robot data ---

  void hear(const LowState_& m) {
    if (m.crc() != sole::crc(m)) {
      ++broken_;
      return;
    }
    std::lock_guard lock(mutex_);
    const auto t = Clock::now();
    const double since = any_ ? std::chrono::duration<double>(t - heard_).count() : 0.002;
    last_ = m;
    heard_ = t;
    time_ = now();
    any_ = true;
    const auto& imu = m.imu_state();
    push_.add(imu.accelerometer(), imu.quaternion(), std::min(since, 0.02));
    const Eigen::Map<const Eigen::Vector3f> accel(imu.accelerometer().data());
    upward_ += 0.002 * (sole::matrix(imu.quaternion()) * accel.cast<double>() - upward_);
    if (raw_.is_open()) keep(m);
  }

  void keep(const LowState_& m) {
    Raw r{};
    r.time = time_;
    r.tick = m.tick();
    std::copy_n(m.imu_state().quaternion().begin(), 4, r.quat);
    std::copy_n(m.imu_state().gyroscope().begin(), 3, r.gyro);
    std::copy_n(m.imu_state().accelerometer().begin(), 3, r.accel);
    for (int j = 0; j < sole::JOINTS; ++j) {
      const auto& motor = m.motor_state()[j];
      r.q[j] = motor.q(), r.dq[j] = motor.dq(), r.tau[j] = motor.tau_est();
    }
    kept_.push_back(r);
  }

  bool heard() {
    std::lock_guard lock(mutex_);
    return any_;
  }

  sole::Joints joints() const {
    sole::Joints q;
    for (int j = 0; j < sole::JOINTS; ++j) q[j] = last_.motor_state()[j].q();
    return q;
  }

  sole::Sense sense() const {
    sole::Sense s;
    s.time = time_;
    s.quat = last_.imu_state().quaternion();
    s.gyro = last_.imu_state().gyroscope();
    for (int j = 0; j < sole::JOINTS; ++j) {
      const auto& m = last_.motor_state()[j];
      s.q[j] = m.q(), s.dq[j] = m.dq(), s.tau[j] = m.tau_est();
    }
    return s;
  }

  // --- 500 times a second ---

  void drive() {
    auto next = Clock::now();
    while (running_) {
      LowCmd_ out;
      {
        std::lock_guard lock(mutex_);
        watch();
        fill(out);
      }
      out.crc() = sole::crc(out);
      command_->Write(out);
      next = std::max(next + 2ms, Clock::now() - 2ms);
      std::this_thread::sleep_until(next);
    }
  }

  // Changes the mode when the operator or a safety check says so.
  void watch() {
    const Remote r(last_.wireless_remote());
    const char key = key_.exchange(0);
    const bool limp = r.held(Remote::L2, Remote::B) || r.held(Remote::L1, Remote::A) || key == 'p';
    const bool stand = r.held(Remote::L2, Remote::UP) || key == 'f';
    const bool walk = r.held(Remote::R1, Remote::X) || key == 'c';
    const bool newly_walk = walk && !walk_held_;
    walk_held_ = walk;
    const auto t = Clock::now();
    if (limp) return go(Mode::LIMP, "operator");
    if (mode_ != Mode::LIMP) {
      const double up = sole::matrix(last_.imu_state().quaternion())(2, 2);
      if (t - heard_ > SILENCE) return go(Mode::LIMP, "NO DATA from the robot");
      if (up < std::cos(LARGEST_TILT)) return go(Mode::LIMP, "TILTED too far");
      if (mode_ == Mode::WALK && t - aimed_ > POLICY_LATE) return go(Mode::LIMP, "POLICY LATE");
    }
    if (stand && mode_ != Mode::STAND) return go(Mode::STAND, "operator");
    if (newly_walk && mode_ == Mode::STAND) {
      const double stood = std::chrono::duration<double>(t - since_).count();
      if (stood < STAND_SECONDS) {
        std::cout << "not yet: still standing up\n";
      } else if (!carries_) {
        std::cout << "not yet: the feet do not carry the robot\n";
      } else if ((upward_ - sole::Vec(0, 0, 9.81)).norm() > 1.0) {
        std::cout << "not yet: at rest the accelerometer should show 9.81 m/s2 upwards, not "
                  << upward_.transpose() << "\n";
      } else if (!options_.flat && map_age_ > MAP_TOO_OLD) {
        std::cout << "not yet: no map (is map_node.py running?)\n";
      } else {
        go(Mode::WALK, "operator");
      }
    }
  }

  void go(Mode mode, const char* why) {
    if (mode == mode_) return;
    std::cout << name(mode_) << " -> " << name(mode) << ": " << why << std::endl;
    mode_ = mode;
    since_ = aimed_ = Clock::now();
    from_ = joints();
    aiming_ = false;
  }

  void fill(LowCmd_& out) const {
    out.mode_pr() = 0;  // ankles by pitch and roll
    out.mode_machine() = last_.mode_machine();
    const double t = std::chrono::duration<double>(Clock::now() - since_).count();
    for (int j = 0; j < sole::JOINTS; ++j) {
      const auto& state = last_.motor_state()[j];
      auto& m = out.motor_cmd()[j];
      m.mode() = 1;
      m.q() = state.q();
      m.dq() = m.tau() = m.kp() = 0;
      m.kd() = DAMPING;
      if (mode_ == Mode::LIMP) continue;
      if (mode_ == Mode::WALK && aiming_) {
        // Never ask for more torque than in training, where the simulator cuts it off.
        const float kp = brain_.kp[j], kd = brain_.kd[j], most = brain_.torque_limit[j];
        const float damp = kd * state.dq();
        const float torque = std::clamp(kp * (target_[j] - state.q()) - damp, -most, most);
        m.q() = state.q() + (torque + damp) / kp;
        m.kp() = kp;
        m.kd() = kd;
      } else {
        const float f = mode_ == Mode::WALK ? 1 : std::min(t / STAND_SECONDS, 1.0);
        m.q() = from_[j] + f * (brain_.q0[j] - from_[j]);
        m.kp() = standKp(j);
        m.kd() = standKd(j);
      }
    }
  }

  // --- 50 times a second ---

  void think() {
    sole::MapPacket map{};
    uint32_t resets = static_cast<uint32_t>(::getpid());  // new for every start of this program
    bool hanging = true, walking = false;
    double heading = 0;
    auto next = Clock::now();
    while (running_) {
      sole::Sense s;
      sole::Push push;
      std::vector<Raw> kept;
      Mode mode;
      std::optional<Remote> remote;
      float hottest = 0;
      {
        std::lock_guard lock(mutex_);
        s = sense();
        std::swap(push, push_);
        std::swap(kept, kept_);
        mode = mode_;
        remote.emplace(last_.wireless_remote());
        for (int j = 0; j < sole::JOINTS; ++j)
          hottest = std::max<float>(hottest, last_.motor_state()[j].temperature()[0]);
      }
      if (!kept.empty())
        raw_.write(reinterpret_cast<const char*>(kept.data()), kept.size() * sizeof(Raw));
      brain_.feel(s, push);
      // On a crane the legs measure nothing. The map starts when the feet first carry.
      if (mode != Mode::WALK && std::max(brain_.loads[0], brain_.loads[1]) < sole::CARRIES) {
        brain_.resetWay();
        hanging = true;
      } else if (hanging) {
        hanging = false;
        ++resets;
      }
      carries_ = !hanging;
      link_.send(s, brain_.moved(), resets);
      if (link_.receive(map) && map.resets == resets) {
        std::copy_n(map.values, sole::MAP, brain_.map.begin());
        map_time_ = map.time;
        if (maps_.is_open()) maps_.write(reinterpret_cast<const char*>(&map), sizeof map);
      }
      if (options_.flat) flatMap();
      const double age = options_.flat ? 0.05 : now() - map_time_;
      map_age_ = age;
      std::array<float, 3> command{};
      sole::Joints target{};
      if (mode == Mode::WALK) {
        const double yaw = sole::heading(sole::matrix(s.quat));
        if (!walking) brain_.startWalk();
        if (!walking || !moves_) heading = yaw;
        command = order(*remote, yaw, heading, age);
        target = brain_.act(s, command, static_cast<float>(std::clamp(age, 0.0, 0.2)));
        const auto number = [](double v) { return std::isfinite(v); };
        const bool numbers = std::all_of(target.begin(), target.end(), number) &&
                             std::all_of(brain_.moved().begin(), brain_.moved().end(), number);
        std::lock_guard lock(mutex_);
        if (numbers) {
          target_ = target;
          aimed_ = Clock::now();
          aiming_ = mode_ == Mode::WALK;
        } else if (mode_ == Mode::WALK) {
          go(Mode::LIMP, "NOT A NUMBER in the robot's data or the policy's answer");
        }
      }
      walking = mode == Mode::WALK;
      const double late = std::chrono::duration<double>(Clock::now() - next).count();
      if (steps_.is_open()) log(s, mode, age, command, target, hottest, late);
      slowest_ = std::max(slowest_.load(), late);
      hottest_ = hottest;
      next = std::max(next + 20ms, Clock::now() - 20ms);
      std::this_thread::sleep_until(next);
    }
  }

  // The sticks as the policy's command. Turning moves the heading that is to be kept.
  std::array<float, 3> order(const Remote& r, double yaw, double& heading, double age) {
    moves_ = (r.lx != 0 || r.ly != 0 || r.rx != 0) && age < MAP_TOO_OLD;
    if (age >= MAP_TOO_OLD && !blind_) std::cout << "NO NEW MAP: standing until one comes\n";
    blind_ = age >= MAP_TOO_OLD;
    if (!moves_) return {0, 0, 0};
    heading = sole::wrap(heading - TURN * r.rx * 0.02);
    const double turn = std::clamp(sole::wrap(heading - yaw), -1.0, 1.0);
    return {r.ly * (r.ly > 0 ? options_.speed : BACK), -r.lx * SIDE, static_cast<float>(turn)};
  }

  // Flat ground at the height of the lowest sole that carries.
  void flatMap() {
    constexpr int cells = sole::MAP / 4;
    const float height = static_cast<float>(brain_.ground + brain_.standing_height);
    std::fill_n(brain_.map.begin(), cells, height);
    std::fill_n(brain_.map.begin() + cells, cells, 0.01f);
    std::fill_n(brain_.map.begin() + 2 * cells, cells, height);
    std::fill_n(brain_.map.begin() + 3 * cells, cells, 0.98f);
  }

  void log(const sole::Sense& s, Mode mode, double age, const std::array<float, 3>& command,
           const sole::Joints& target, float hottest, double late) {
    Record r{};
    r.time = s.time;
    r.mode = static_cast<int32_t>(mode);
    r.map_age = static_cast<float>(age);
    std::copy(command.begin(), command.end(), r.command);
    std::copy(s.quat.begin(), s.quat.end(), r.quat);
    std::copy(s.gyro.begin(), s.gyro.end(), r.gyro);
    std::copy(s.q.begin(), s.q.end(), r.q);
    std::copy(s.dq.begin(), s.dq.end(), r.dq);
    std::copy(s.tau.begin(), s.tau.end(), r.tau);
    std::copy(target.begin(), target.end(), r.target);
    std::copy(brain_.moved().begin(), brain_.moved().end(), r.moved);
    std::copy(brain_.loads.begin(), brain_.loads.end(), r.loads);
    std::copy(brain_.lookups.begin(), brain_.lookups.end(), r.lookups);
    r.hottest = hottest;
    r.late = static_cast<float>(late);
    steps_.write(reinterpret_cast<const char*>(&r), sizeof r);
  }

  // --- The terminal ---

  void watchKeys() {
    termios before{};
    const bool terminal = ::isatty(STDIN_FILENO) && ::tcgetattr(STDIN_FILENO, &before) == 0;
    if (terminal) {
      termios raw = before;
      raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
      raw.c_cc[VMIN] = 0, raw.c_cc[VTIME] = 1;
      ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    }
    auto report = Clock::now();
    while (!interrupted) {
      char c = 0;
      if (terminal && ::read(STDIN_FILENO, &c, 1) == 1) key_ = c;
      if (!terminal) std::this_thread::sleep_for(50ms);
      if (Clock::now() - report < 2s) continue;
      report = Clock::now();
      std::printf("%-8s  map %4.0f ms old  policy step %4.1f ms at most  hottest motor %3.0f C%s\n",
                  name(mode_), 1e3 * std::min(map_age_.load(), 9.999), 1e3 * slowest_.exchange(0),
                  hottest_.load(), broken_ ? "  BROKEN MESSAGES from the robot" : "");
      std::fflush(stdout);
    }
    if (terminal) ::tcsetattr(STDIN_FILENO, TCSANOW, &before);
  }

  const Options options_;
  sole::Brain brain_;    // used by think() only, except for its constants
  sole::MapLink link_;
  std::ofstream steps_, maps_, raw_;
  std::shared_ptr<unitree::robot::ChannelSubscriber<LowState_>> state_;
  std::shared_ptr<unitree::robot::ChannelPublisher<LowCmd_>> command_;

  std::mutex mutex_;  // guards the next block
  LowState_ last_;
  Clock::time_point heard_, since_, aimed_;
  double time_ = 0;
  bool any_ = false, aiming_ = false, walk_held_ = false;
  std::atomic<Mode> mode_{Mode::LIMP};
  sole::Joints from_{}, target_{};
  sole::Push push_;  // since the last step of think()
  sole::Vec upward_{0, 0, 9.81};  // mean of the accelerometer over a second, along the world's axes
  std::vector<Raw> kept_;

  double map_time_ = 0;                 // think() only
  bool moves_ = false, blind_ = false;  // think() only
  std::atomic<bool> running_{true}, carries_{false};
  std::atomic<char> key_{0};
  std::atomic<int> broken_{0};
  std::atomic<double> map_age_{1e9}, slowest_{0};
  std::atomic<float> hottest_{0};
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&] {
      if (++i >= argc) throw std::runtime_error(a + " needs a value");
      return std::string(argv[i]);
    };
    if (a == "--network") o.network = value();
    else if (a == "--speed") o.speed = std::stof(value());
    else if (a == "--log") o.log = value();
    else if (a == "--flat") o.flat = true;
    else if (a[0] != '-' && o.model.empty()) o.model = a;
    else throw std::runtime_error("unknown argument " + a);
  }
  if (o.model.empty() || o.network.empty())
    throw std::runtime_error(
        "usage: sole_ctrl MODEL_DIR --network eth0 [--speed 0.7] [--log FOLDER] [--flat]");
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, [](int) { interrupted = true; });
  std::signal(SIGTERM, [](int) { interrupted = true; });
  try {
    Walker walker(parse(argc, argv));
    walker.connect();
    walker.run();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
}
