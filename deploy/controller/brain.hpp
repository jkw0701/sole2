// The control loop of the robot, step by step what sole2.deploy.Controller does in Python.
// tests/test_controller.py replays a recorded walk through both.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace sole {

constexpr int JOINTS = 29, HISTORY = 10, FRAME = 6 + 3 * JOINTS, LOOKUPS = 8;
constexpr int MAP_X = 60, MAP_Y = 40, MAP = 4 * MAP_X * MAP_Y;
constexpr double CARRIES = 50.0;  // a foot counts as standing from this load (N) on
using Joints = std::array<float, JOINTS>;
using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;

// What the robot measures at one moment.
struct Sense {
  double time = 0;                        // seconds, system clock
  std::array<float, 4> quat{1, 0, 0, 0};  // attitude of the pelvis (w, x, y, z)
  std::array<float, 3> gyro{};            // its rotation rate, in its own frame
  Joints q{}, dq{}, tau{};
};

inline Mat matrix(double w, double x, double y, double z) {
  Mat m;
  m << 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y);
  return m;
}

inline Mat matrix(const std::array<float, 4>& q) { return matrix(q[0], q[1], q[2], q[3]); }
inline double heading(const Mat& m) { return std::atan2(m(1, 0), m(0, 0)); }
inline double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }
inline Vec turned(const Vec& v, double yaw) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  return {c * v.x() - s * v.y(), s * v.x() + c * v.y(), v.z()};
}

// Readings of the accelerometer, added up between two control steps.
struct Push {
  Vec gain = Vec::Zero(), way = Vec::Zero();  // change of velocity, and the way due to it
  double span = 0;

  // One reading (m/s2, 9.81 upwards at rest) that holds for `dt` seconds.
  void add(const std::array<float, 3>& accel, const std::array<float, 4>& quat, double dt) {
    const Vec change = (matrix(quat) * Vec(accel[0], accel[1], accel[2]) - Vec(0, 0, 9.81)) * dt;
    way += (gain + 0.5 * change) * dt;
    gain += change;
    span += dt;
  }
};

// A filter of the pelvis' velocity: the accelerometer says how it changes, the feet that stand
// say what it is. The same as sole2.odometry.Odometry, which explains the numbers.
class Odometry {
 public:
  using Corners = std::array<std::array<Vec, 4>, 2>;

  Vec imu = Vec::Zero();           // where the IMU sits in the pelvis' frame
  std::array<double, 4> moved{};  // x, y in the first heading frame, turn, rise

  void reset() {
    moved = {};
    velocity_.setZero();
    pull_.setZero();
    variance_ = 0.01;
    fresh_ = true;
  }

  // One tick: sole corners from the pelvis, along the axes of the world.
  void update(const Corners& corners, const std::array<double, 2>& loads, const Push& push,
              const Vec& gyro, const Mat& rot) {
    const double yaw = heading(rot);
    const Vec arm = rot * imu, swing = rot * gyro.cross(imu);
    if (fresh_) {
      first_yaw_ = yaw;
    } else if (push.span > 0) {
      const Vec pull = rot * pull_ * push.span;
      const Vec mean = velocity_ + swing_ + (push.way - (arm - arm_)) / push.span - 0.5 * pull;
      variance_ += SHAKES * SHAKES;
      const std::array<double, 2> held{std::min(loads_[0], loads[0]), std::min(loads_[1], loads[1])};
      Vec fix = Vec::Zero();
      const int first = held[1] > held[0] ? 1 : 0;
      for (const int f : {first, 1 - first}) {
        const Vec error = atRest(corners_[f], corners[f], push.span, mean + fix) - mean - fix;
        const double trust = std::clamp(held[f] / FULL_LOAD, 0.02, 1.0);
        const double off = error.squaredNorm() / (SLIPS * SLIPS);
        const double doubt = (CREEPS / trust) * (CREEPS / trust) * (1 + off * off);
        const double share = variance_ / (variance_ + doubt);
        fix += share * error;
        variance_ *= 1 - share;
      }
      const Vec step = turned((mean + fix) * push.span, -first_yaw_);
      velocity_ += push.gain - pull - (swing - swing_) + fix;
      pull_ -= LEARNS * (rot.transpose() * fix) / push.span;
      pull_ = pull_.cwiseMax(-0.5).cwiseMin(0.5);
      moved[0] += step.x();
      moved[1] += step.y();
      moved[2] += wrap(yaw - yaw_);
      moved[3] += step.z();
    }
    corners_ = corners, loads_ = loads, yaw_ = yaw, arm_ = arm, swing_ = swing;
    fresh_ = false;
  }

 private:
  static constexpr double FULL_LOAD = 250, SHAKES = 0.02, CREEPS = 0.05, SLIPS = 0.15,
                          LEARNS = 0.02;

  // The pelvis' velocity if this foot stands, by the corners that are low and move little.
  static Vec atRest(const std::array<Vec, 4>& before, const std::array<Vec, 4>& now, double span,
                    const Vec& expected) {
    std::array<Vec, 4> seen;
    std::array<double, 4> cost;
    double lowest = 1e9;
    for (int c = 0; c < 4; ++c) lowest = std::min(lowest, 0.5 * (before[c].z() + now[c].z()));
    for (int c = 0; c < 4; ++c) {
      seen[c] = (before[c] - now[c]) / span;
      const double above = 0.5 * (before[c].z() + now[c].z()) - lowest;
      cost[c] = std::min(above / 0.012, 6.0) + (seen[c] - expected).norm() / 0.05;
    }
    const double least = *std::min_element(cost.begin(), cost.end());
    Vec sum = Vec::Zero();
    double total = 0;
    for (int c = 0; c < 4; ++c) {
      const double rests = std::exp(least - cost[c]);
      sum += rests * seen[c];
      total += rests;
    }
    return sum / total;
  }

  bool fresh_ = true;
  Corners corners_{};
  std::array<double, 2> loads_{};
  double yaw_ = 0, first_yaw_ = 0, variance_ = 0.01;
  Vec velocity_ = Vec::Zero(), arm_ = Vec::Zero(), swing_ = Vec::Zero();
  Vec pull_ = Vec::Zero();  // steady error of the accelerometer in the pelvis' frame
};

// Keeps a robot that is told to stand from creeping away; sole2.deploy.Anchor explains it.
struct Anchor {
  double halt = 0, gain = 0, leash = 0, fade = 1;
  Eigen::Vector2d place = Eigen::Vector2d::Zero(), shift = Eigen::Vector2d::Zero();
  double stood = 0;

  void reset() {
    place.setZero(), shift.setZero();
    stood = 0;
  }

  // What to add to the measured x and y of gravity; `moved` comes from Odometry.
  Eigen::Vector2d update(bool stand, const std::array<double, 4>& moved, double dt) {
    const Eigen::Vector2d at(moved[0], moved[1]);
    stood = stand ? stood + dt : 0;
    if (stood <= halt) place = at;
    Eigen::Vector2d way = at - place;
    way *= std::min(1.0, leash / std::max(way.norm(), 1e-9));
    place = at - way;
    const Vec wanted = gain * turned(Vec(way.x(), way.y(), 0), -moved[2]);
    const double most = gain * leash * dt / fade;
    shift += (wanted.head<2>() - shift).cwiseMax(-most).cwiseMin(most);
    return shift;
  }
};

// Keeps a robot that walks sideways or back on its course; sole2.deploy.Course explains it.
struct Course {
  double gain = 0, leash = 0;
  Eigen::Vector2d off = Eigen::Vector2d::Zero(), last = Eigen::Vector2d::Zero();
  bool fresh = true;

  void reset() {
    off.setZero();
    fresh = true;
  }

  // The command (ahead, left, turning) to walk by; `moved` comes from Odometry.
  std::array<float, 3> update(std::array<float, 3> command, const std::array<double, 4>& moved) {
    const Eigen::Vector2d at(moved[0], moved[1]), step = fresh ? Eigen::Vector2d(0, 0) : at - last;
    last = at;
    fresh = false;
    if (command[1] == 0 && command[0] >= 0) {  // stands or goes straight ahead
      off.setZero();
      return command;
    }
    const Vec asked(command[0], command[1], 0);
    const Eigen::Vector2d way = turned(asked, moved[2]).head<2>() / asked.norm();
    off -= step;
    off -= off.dot(way) * way;
    off *= std::min(1.0, leash / std::max(off.norm(), 1e-9));
    const Vec back = gain * turned(Vec(off.x(), off.y(), 0), -moved[2]);
    command[0] = static_cast<float>(asked.x() + back.x());
    command[1] = static_cast<float>(asked.y() + back.y());
    return command;
  }
};

class Brain {
 public:
  Joints q0{}, kp{}, kd{}, torque_limit{};
  std::vector<std::string> joints;
  int machine_type = 0;       // the kind of G1 that the policy is for
  double standing_height = 0;  // of the pelvis; heights in maps count from there
  std::array<float, MAP> map{};
  std::array<double, 2> loads{};           // vertical force on each foot (N)
  double ground = 0;                       // lowest sole corner, from the pelvis
  std::array<float, LOOKUPS> lookups{};    // where the policy looked for its next footholds
  Joints action{};

  explicit Brain(const std::string& folder)
      : env_(ORT_LOGGING_LEVEL_WARNING, "sole"), session_(nullptr) {
    std::ifstream file(folder + "/robot.json");
    if (!file) throw std::runtime_error("no robot.json in " + folder);
    nlohmann::json r;
    file >> r;
    joints = r.at("joints").get<std::vector<std::string>>();
    if (joints.size() != JOINTS || r.at("history") != HISTORY ||
        r.at("map").at("shape") != std::vector<int>{MAP_X, MAP_Y})
      throw std::runtime_error("robot.json is for another robot or policy than this program");
    machine_type = r.at("machine_type");
    standing_height = r.at("standing_height");
    q0 = r.at("default_pos").get<Joints>();
    kp = r.at("kp").get<Joints>();
    kd = r.at("kd").get<Joints>();
    torque_limit = r.at("torque_limit").get<Joints>();
    scale_ = r.at("action_scale").get<Joints>();
    const auto& s = r.at("scales");
    gyro_ = s.at("gyro"), gravity_ = s.at("gravity"), pos_ = s.at("joint_pos");
    vel_ = s.at("joint_vel"), act_ = s.at("action");
    const auto vec = [](const nlohmann::json& v) { return Vec(v.at(0), v.at(1), v.at(2)); };
    for (int f = 0; f < 2; ++f) {
      for (int k = 0; k < 6; ++k) {
        const auto& link = r.at("legs").at(f).at(k);
        const auto& q = link.at("quat");
        legs_[f][k] = {link.at("joint"), vec(link.at("pos")), vec(link.at("axis")),
                       matrix(q.at(0), q.at(1), q.at(2), q.at(3))};
      }
    }
    for (int c = 0; c < 4; ++c) sole_[c] = vec(r.at("sole_corners").at(c));
    odometry_.imu = vec(r.at("imu"));
    const auto& a = r.at("anchor");
    anchor_.halt = a.at("halt"), anchor_.gain = a.at("gain");
    anchor_.leash = a.at("leash"), anchor_.fade = a.at("fade");
    course_.gain = r.at("course").at("gain"), course_.leash = r.at("course").at("leash");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    session_ = Ort::Session(env_, (folder + "/policy.onnx").c_str(), options);
  }

  const std::array<double, 4>& moved() const { return odometry_.moved; }

  // Forget the way so far.
  void resetWay() {
    odometry_.reset();
    course_.reset();
    loads = {};
  }

  // Forget what the policy has seen and done.
  void startWalk() {
    history_.clear();
    anchor_.reset();
    course_.reset();
    action.fill(0);
  }

  // Follow the pelvis; called 50 times a second with the accelerometer's readings in between.
  void feel(const Sense& s, const Push& push) {
    const Mat rot = matrix(s.quat);
    Odometry::Corners corners;
    ground = 0;
    for (int f = 0; f < 2; ++f) {
      Mat turn = Mat::Identity();
      Vec at = Vec::Zero();
      std::array<Vec, 6> axes, anchors;
      for (int k = 0; k < 6; ++k) {
        const Link& link = legs_[f][k];
        at += turn * link.pos;
        turn *= link.turn;
        axes[k] = turn * link.axis;
        anchors[k] = at;
        const double half = 0.5 * s.q[link.joint];
        const Vec v = std::sin(half) * link.axis;
        turn *= matrix(std::cos(half), v.x(), v.y(), v.z());
      }
      Vec centre = Vec::Zero();
      std::array<Vec, 4> body;
      for (int c = 0; c < 4; ++c) {
        body[c] = at + turn * sole_[c];
        centre += 0.25 * body[c];
      }
      // The force of the ground that the leg's torques hold up; slightly damped, for nearly
      // straight knees. The leg's own weight and inertia are left out.
      Eigen::Matrix<double, 6, 6> jacobian;
      Eigen::Matrix<double, 6, 1> torque;
      for (int k = 0; k < 6; ++k) {
        jacobian.col(k) << axes[k].cross(centre - anchors[k]), axes[k];
        torque(k) = s.tau[legs_[f][k].joint];
      }
      const Eigen::Matrix<double, 6, 6> square =
          jacobian * jacobian.transpose() + 1e-5 * Eigen::Matrix<double, 6, 6>::Identity();
      const Eigen::Matrix<double, 6, 1> force = -square.ldlt().solve(jacobian * torque);
      loads[f] = rot.row(2).dot(force.head<3>());
      for (int c = 0; c < 4; ++c) {
        corners[f][c] = rot * body[c];
        ground = std::min(ground, corners[f][c].z());
      }
    }
    odometry_.update(corners, loads, push, Vec(s.gyro[0], s.gyro[1], s.gyro[2]), rot);
  }

  // Joint targets for the next 20 ms.
  Joints act(const Sense& s, std::array<float, 3> command, float age) {
    std::array<float, FRAME> frame;
    Vec gravity = -matrix(s.quat).row(2).transpose();
    const bool stand = command[0] == 0 && command[1] == 0 && command[2] == 0;
    gravity.head<2>() += anchor_.update(stand, odometry_.moved, 0.02);
    command = course_.update(command, odometry_.moved);
    for (int k = 0; k < 3; ++k) {
      frame[k] = gyro_ * s.gyro[k];
      frame[3 + k] = gravity_ * gravity[k];
    }
    for (int j = 0; j < JOINTS; ++j) {
      frame[6 + j] = pos_ * (s.q[j] - q0[j]);
      frame[6 + JOINTS + j] = vel_ * s.dq[j];
      frame[6 + 2 * JOINTS + j] = act_ * action[j];
    }
    if (history_.empty()) {
      history_.assign(HISTORY, frame);
    } else {
      history_.pop_front();
      history_.push_back(frame);
    }
    std::array<float, HISTORY * FRAME> proprio;
    for (int k = 0; k < HISTORY; ++k)
      std::copy(history_[k].begin(), history_[k].end(), proprio.begin() + k * FRAME);

    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto tensor = [&](float* data, size_t size, const std::vector<int64_t>& shape) {
      return Ort::Value::CreateTensor<float>(memory, data, size, shape.data(), shape.size());
    };
    std::array<Ort::Value, 4> inputs{
        tensor(proprio.data(), proprio.size(), {1, HISTORY * FRAME}),
        tensor(command.data(), 3, {1, 3}), tensor(&age, 1, {1, 1}),
        tensor(map.data(), MAP, {1, 4, MAP_X, MAP_Y})};
    const char* in[] = {"proprio", "command", "age", "map"};
    const char* out[] = {"action", "lookups"};
    auto result = session_.Run(Ort::RunOptions{nullptr}, in, inputs.data(), 4, out, 2);
    std::copy_n(result[0].GetTensorData<float>(), JOINTS, action.begin());
    std::copy_n(result[1].GetTensorData<float>(), LOOKUPS, lookups.begin());
    Joints target;
    for (int j = 0; j < JOINTS; ++j) target[j] = q0[j] + scale_[j] * action[j];
    return target;
  }

 private:
  struct Link {
    int joint;
    Vec pos, axis;
    Mat turn;
  };

  Joints scale_{};
  float gyro_, gravity_, pos_, vel_, act_;
  std::array<std::array<Link, 6>, 2> legs_;
  std::array<Vec, 4> sole_;
  Odometry odometry_;
  Anchor anchor_;
  Course course_;
  std::deque<std::array<float, FRAME>> history_;
  Ort::Env env_;
  Ort::Session session_;
};

}  // namespace sole
