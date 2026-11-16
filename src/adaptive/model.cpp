#include "adaptive/model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>

namespace acpe {

void compute_features(const Problem& p, const Kernel& k, const HwInfo& hw, double* f) {
  const double L1 = std::max<size_t>(1, hw.cache.l1d);
  const double L2 = std::max<size_t>(1, hw.cache.l2);
  const double L3 = std::max<size_t>(1, hw.cache.l3);
  const double fp = static_cast<double>(std::max<size_t>(1, footprint_bytes(p)));
  const double lb = std::max(1.0, logical_bytes(p));
  const double wu = std::max(1.0, work_units(p));
  f[0] = 1.0;
  f[1] = std::log10(static_cast<double>(std::max<size_t>(1, p.n)));
  f[2] = std::log10(static_cast<double>(std::max<size_t>(1, p.m)));
  f[3] = std::log10(static_cast<double>(std::max<size_t>(1, p.k)));
  f[4] = std::log10(lb);
  f[5] = std::log10(wu);
  f[6] = std::log10(static_cast<double>(std::max(1, k.threads)));
  f[7] = std::log10(static_cast<double>(k.tile + 1));
  f[8] = k.simd ? 1.0 : 0.0;
  f[9] = k.blocked ? 1.0 : 0.0;
  f[10] = k.parallel ? 1.0 : 0.0;
  f[11] = std::log10(fp / L1 + 1.0);
  f[12] = std::log10(fp / L2 + 1.0);
  f[13] = std::log10(fp / L3 + 1.0);
  f[14] = std::log10(wu / lb + 1.0);
}

double LinearModel::predict(const double* f) const {
  double s = w.empty() ? 0.0 : w[0];
  for (int i = 0; i < NFEATURES; ++i) {
    double sd = (i < static_cast<int>(std.size()) && std[i] > 1e-12) ? std[i] : 1.0;
    double mu = i < static_cast<int>(mean.size()) ? mean[i] : 0.0;
    s += w[static_cast<size_t>(i) + 1] * ((f[i] - mu) / sd);
  }
  return s;
}

double TreeModel::predict(const double* f) const {
  if (nodes.empty()) return 0.0;
  int idx = 0;
  for (int guard = 0; guard < 256 && nodes[idx].feat >= 0; ++guard)
    idx = (f[nodes[idx].feat] <= nodes[idx].thr) ? nodes[idx].left : nodes[idx].right;
  return nodes[idx].value;
}

namespace {

bool solve_linear(std::vector<std::vector<double>> A, std::vector<double> b,
                  std::vector<double>& x) {
  const int n = static_cast<int>(b.size());
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r)
      if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
    if (std::fabs(A[piv][col]) < 1e-14) return false;
    std::swap(A[piv], A[col]);
    std::swap(b[piv], b[col]);
    const double d = A[col][col];
    for (int c = col; c < n; ++c) A[col][c] /= d;
    b[col] /= d;
    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double factor = A[r][col];
      if (factor == 0) continue;
      for (int c = col; c < n; ++c) A[r][c] -= factor * A[col][c];
      b[r] -= factor * b[col];
    }
  }
  x = b;
  return true;
}

LinearModel fit_ridge(const std::vector<std::vector<double>>& X,
                      const std::vector<double>& y, double lambda) {
  LinearModel m;
  m.ridge = lambda;
  const int n = static_cast<int>(X.size());
  m.mean.assign(NFEATURES, 0.0);
  m.std.assign(NFEATURES, 1.0);
  if (n == 0) {
    m.w.assign(NFEATURES + 1, 0.0);
    return m;
  }
  for (const auto& row : X)
    for (int j = 0; j < NFEATURES; ++j) m.mean[j] += row[j];
  for (double& v : m.mean) v /= n;
  for (const auto& row : X)
    for (int j = 0; j < NFEATURES; ++j) {
      double d = row[j] - m.mean[j];
      m.std[j] += d * d;
    }
  for (double& v : m.std) v = std::sqrt(v / std::max(1, n - 1));
  for (double& v : m.std)
    if (v < 1e-12) v = 1.0;

  const int dim = NFEATURES + 1;
  std::vector<std::vector<double>> A(dim, std::vector<double>(dim, 0.0));
  std::vector<double> b(dim, 0.0);
  for (int i = 0; i < n; ++i) {
    std::vector<double> z(dim);
    z[0] = 1.0;
    for (int j = 0; j < NFEATURES; ++j) z[j + 1] = (X[i][j] - m.mean[j]) / m.std[j];
    for (int r = 0; r < dim; ++r) {
      b[r] += z[r] * y[i];
      for (int c = 0; c < dim; ++c) A[r][c] += z[r] * z[c];
    }
  }
  for (int j = 1; j < dim; ++j) A[j][j] += lambda;
  std::vector<double> w;
  if (!solve_linear(A, b, w)) w.assign(dim, 0.0);
  // Guard against pathological blow-ups on tiny/duplicated training sets.
  for (double v : w)
    if (!std::isfinite(v)) {
      w.assign(dim, 0.0);
      break;
    }
  m.w = std::move(w);
  return m;
}

struct Grouped {
  std::vector<std::vector<double>> X;
  std::vector<double> y;
  std::vector<std::string> group;
};

double ridge_cv_rmse(const Grouped& d, double lambda, const HwInfo& hw) {
  (void)hw;
  std::vector<std::string> groups = d.group;
  std::sort(groups.begin(), groups.end());
  groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
  if (groups.size() < 2) return 1e18;
  double sse = 0;
  size_t total = 0;
  for (const auto& g : groups) {
    std::vector<std::vector<double>> Xtr;
    std::vector<double> ytr;
    std::vector<int> hold;
    for (size_t i = 0; i < d.X.size(); ++i) {
      if (d.group[i] == g) {
        hold.push_back(static_cast<int>(i));
      } else {
        Xtr.push_back(d.X[i]);
        ytr.push_back(d.y[i]);
      }
    }
    if (Xtr.size() < 8) continue;
    LinearModel m = fit_ridge(Xtr, ytr, lambda);
    for (int i : hold) {
      double p = m.predict(d.X[i].data());
      sse += (p - d.y[i]) * (p - d.y[i]);
      ++total;
    }
  }
  if (total == 0) return 1e18;
  return std::sqrt(sse / total);
}

struct TreeBuilder {
  const std::vector<std::vector<double>>& X;
  const std::vector<double>& y;
  std::vector<TreeNode> nodes;
  int max_depth = 5;
  int min_leaf = 8;

  static double sse_of(double sum, double sumsq, size_t count) {
    if (count == 0) return 0;
    return sumsq - sum * sum / static_cast<double>(count);
  }

  int build(std::vector<int> idx, int depth) {
    const int self = static_cast<int>(nodes.size());
    nodes.push_back({});
    double sum = 0;
    for (int i : idx) sum += y[i];
    const double value = idx.empty() ? 0.0 : sum / idx.size();
    nodes[self].value = value;
    if (depth >= max_depth || idx.size() < static_cast<size_t>(2 * min_leaf)) return self;

    double total_sq = 0;
    for (int i : idx) total_sq += y[i] * y[i];
    const size_t total_n = idx.size();
    double best_sse = sse_of(sum, total_sq, total_n);
    const double parent_sse = best_sse;
    int best_feat = -1;
    double best_thr = 0;

    for (int f = 0; f < NFEATURES; ++f) {
      std::vector<std::pair<double, int>> vals;
      vals.reserve(idx.size());
      for (int i : idx) vals.push_back({X[i][f], i});
      std::sort(vals.begin(), vals.end());
      double lsum = 0, lsq = 0;
      size_t ln = 0;
      for (size_t i = 0; i + 1 < vals.size(); ++i) {
        lsum += y[vals[i].second];
        lsq += y[vals[i].second] * y[vals[i].second];
        ++ln;
        if (vals[i].first == vals[i + 1].first) continue;
        const size_t rn = total_n - ln;
        if (ln < static_cast<size_t>(min_leaf) || rn < static_cast<size_t>(min_leaf))
          continue;
        double rs = sum - lsum, rsq = total_sq - lsq;
        double sse = sse_of(lsum, lsq, ln) + sse_of(rs, rsq, rn);
        if (sse < best_sse) {
          best_sse = sse;
          best_feat = f;
          best_thr = 0.5 * (vals[i].first + vals[i + 1].first);
        }
      }
    }
    if (best_feat < 0 || best_sse > parent_sse - 1e-12) return self;

    std::vector<int> left, right;
    for (int i : idx) {
      if (X[i][best_feat] <= best_thr)
        left.push_back(i);
      else
        right.push_back(i);
    }
    if (left.size() < static_cast<size_t>(min_leaf) ||
        right.size() < static_cast<size_t>(min_leaf))
      return self;
    int li = build(std::move(left), depth + 1);
    int ri = build(std::move(right), depth + 1);
    nodes[self].feat = best_feat;
    nodes[self].thr = best_thr;
    nodes[self].left = li;
    nodes[self].right = ri;
    return self;
  }
};

TreeModel fit_tree(const std::vector<std::vector<double>>& X,
                   const std::vector<double>& y) {
  TreeModel t;
  TreeBuilder b{X, y};
  std::vector<int> idx(X.size());
  std::iota(idx.begin(), idx.end(), 0);
  b.build(std::move(idx), 0);
  t.nodes = std::move(b.nodes);
  return t;
}

}  // namespace

ModelSet ModelSet::train(const std::vector<TrainingSample>& samples, const HwInfo& hw) {
  ModelSet ms;
  for (int w = 0; w < WCOUNT; ++w) {
    const Workload wl = static_cast<Workload>(w);
    Grouped d;
    for (const auto& s : samples) {
      if (wi(s.p.w) != w) continue;
      Kernel meta{s.kernel_id, s.p.w, s.threads, s.tile, s.simd != 0,
                  s.blocked != 0, s.parallel != 0, nullptr};
      double f[NFEATURES];
      compute_features(s.p, meta, hw, f);
      d.X.emplace_back(f, f + NFEATURES);
      d.y.push_back(std::log10(std::max(1.0, s.time_ns)));
      d.group.push_back(problem_label(s.p));
    }
    if (d.X.size() < 16) continue;
    auto& wm = ms.models_[w];
    wm.present = true;
    const double lambdas[] = {1e-3, 1e-2, 1e-1, 1.0, 10.0};
    double best_lam = 0.1, best_rmse = 1e18;
    for (double lam : lambdas) {
      double r = ridge_cv_rmse(d, lam, hw);
      if (r < best_rmse) {
        best_rmse = r;
        best_lam = lam;
      }
    }
    wm.lin = fit_ridge(d.X, d.y, best_lam);
    wm.tree = fit_tree(d.X, d.y);
  }
  return ms;
}

bool ModelSet::save(const std::string& path) const {
  std::ofstream o(path);
  if (!o) return false;
  o << "ACPE_MODEL 1\nnf " << NFEATURES << "\n";
  o.precision(17);
  for (int w = 0; w < WCOUNT; ++w) {
    const auto& m = models_[w];
    o << "workload " << workload_name(static_cast<Workload>(w)) << " "
      << (m.present ? 1 : 0) << "\n";
    if (!m.present) continue;
    o << "ridge " << m.lin.ridge << "\n";
    o << "mean";
    for (double v : m.lin.mean) o << " " << v;
    o << "\n std";
    for (double v : m.lin.std) o << " " << v;
    o << "\n w";
    for (double v : m.lin.w) o << " " << v;
    o << "\n tree " << m.tree.nodes.size() << "\n";
    for (const auto& n : m.tree.nodes)
      o << "node " << n.left << " " << n.right << " " << n.feat << " " << n.thr << " "
        << n.value << "\n";
  }
  return true;
}

bool ModelSet::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) return false;
  std::string tok;
  int version = 0, nf = 0;
  in >> tok >> version >> tok >> nf;
  if (tok != "nf" || version != 1 || nf != NFEATURES) return false;
  for (int w = 0; w < WCOUNT; ++w) {
    std::string wname;
    int present = 0;
    in >> tok >> wname >> present;
    if (tok != "workload") return false;
    auto& m = models_[w];
    m = WorkloadModel{};
    m.present = present != 0;
    if (!m.present) continue;
    in >> tok >> m.lin.ridge;
    if (tok != "ridge") return false;
    m.lin.mean.assign(NFEATURES, 0);
    m.lin.std.assign(NFEATURES, 1);
    m.lin.w.assign(NFEATURES + 1, 0);
    in >> tok;
    for (int j = 0; j < NFEATURES; ++j) in >> m.lin.mean[j];
    in >> tok;
    for (int j = 0; j < NFEATURES; ++j) in >> m.lin.std[j];
    in >> tok;
    for (int j = 0; j <= NFEATURES; ++j) in >> m.lin.w[j];
    size_t nn = 0;
    in >> tok >> nn;
    m.tree.nodes.assign(nn, {});
    for (size_t i = 0; i < nn; ++i) {
      auto& n = m.tree.nodes[i];
      in >> tok >> n.left >> n.right >> n.feat >> n.thr >> n.value;
      if (tok != "node") return false;
    }
  }
  return in.good() || in.eof();
}

}  // namespace acpe
