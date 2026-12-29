#include "../runtime/rows.hpp"
#include <cassert>
#include <climits>
#include <cfenv>
#include <limits>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

using vg::RowTeam;

struct Ranges {
  RowTeam* team;
  std::atomic<int> calls{};
  struct Slice {
    int begin, end;
    std::thread::id id;
  } slices[6]{};
};

static void record(void* ctx, int begin, int end) {
  auto& r = *static_cast<Ranges*>(ctx);
  int slot = r.calls++;
  assert(slot < 6);
  r.slices[slot] = {begin, end, std::this_thread::get_id()};
  // Re-enter from the caller and the workers without waiting for ourselves.
  if (r.team) {
    Ranges nested{nullptr};
    int n = r.team->run(7, 100000, 1, &nested, record);
    assert(n == 1 && nested.calls == 1 && nested.slices[0].id == r.slices[slot].id);
  }
}

struct Mode {
  int rounding;
  bool flush;
};

static void verifyMode(void* ctx, int, int) {
  auto mode = *static_cast<Mode*>(ctx);
  volatile float half = std::numeric_limits<float>::epsilon() * 0.5f;
  volatile float rounded = 1.f + half;
  assert((rounded > 1.f) == (mode.rounding == FE_UPWARD));
#if defined(_M_X64) || defined(__x86_64__)
  assert((_mm_getcsr() & 0x8040) == (mode.flush ? 0x8040u : 0u));
  volatile float normal = std::numeric_limits<float>::min();
  volatile float tiny = normal * 0.5f;
  assert((tiny == 0) == mode.flush);
#endif
}

static void checkModes(RowTeam& team, int n) {
  int original = std::fegetround();
#if defined(_M_X64) || defined(__x86_64__)
  unsigned csr = _mm_getcsr();
#endif
  for (int i = 0; i < 8; ++i) {
    Mode mode{i & 2 ? FE_DOWNWARD : FE_UPWARD, bool(i & 1)};
    assert(std::fesetround(mode.rounding) == 0);
#if defined(_M_X64) || defined(__x86_64__)
    _mm_setcsr((_mm_getcsr() & ~0x8040u) | (mode.flush ? 0x8040u : 0u));
#endif
    if (i & 4)
      assert(team.repeat(31, 20000, 7, &mode, [](void* ctx, int b, int e, int) {
        verifyMode(ctx, b, e);
      }) == n);
    else
      assert(team.run(31, 20000, 1, &mode, verifyMode) == n);
    verifyMode(&mode, 0, 0);
  }
  assert(std::fesetround(original) == 0);
#if defined(_M_X64) || defined(__x86_64__)
  _mm_setcsr(csr);
#endif
}

static int check(RowTeam& team, int rows, int cols, int cost, bool nested = false) {
  Ranges r{nested ? &team : nullptr};
  int n = team.run(rows, cols, cost, &r, record);
  assert(n == r.calls);
  auto* s = r.slices;
  std::sort(s, s + n, [](auto a, auto b) { return a.begin < b.begin; });
  for (int i = 0; i < n; ++i) {
    assert(s[i].begin == (i ? s[i-1].end : 0));
    assert(s[i].begin < s[i].end);
    assert((s[i].id == std::this_thread::get_id()) == (i == 0));
    for (int j = 0; j < i; ++j) assert(s[i].id != s[j].id);
  }
  assert(!n || s[n-1].end == rows);
  return n;
}

struct Grid {
  static constexpr int rows = 31;
  int values[2][rows]{};
  std::thread::id owner[rows];
};

static void advance(void* ctx, int begin, int end, int step) {
  auto& g = *static_cast<Grid*>(ctx);
  for (int i = begin; i < end; ++i) {
    if (!step) g.owner[i] = std::this_thread::get_id();
    assert(g.owner[i] == std::this_thread::get_id());
    int previous = g.values[step % 2][(i + 1) % Grid::rows];
    assert(previous == step);
    g.values[1 - step % 2][i] = previous + 1;
  }
}

int main() {
  RowTeam team;
  assert(check(team, 0, 1, 1) == 0);
  assert(check(team, 128, 128, 1) == 1);
  int n = check(team, INT_MAX, INT_MAX, INT_MAX, true);
  auto setting = std::getenv("VG_THREADS");
  assert(n == (setting && std::string_view(setting) == "1" ? 1 :
               int(std::clamp(std::thread::hardware_concurrency(), 1u, 6u))));
  assert(check(team, 224, 1023, 1) == 1);
  assert(check(team, 224, 1024, 1) == std::min(n, 3));
  assert(check(team, 448, 255, 4) == 1);
  assert(check(team, 448, 256, 4) == n);
  assert(check(team, 2, INT_MAX, 1) == std::min(n, 2));
  // A tiny outer call leaves the workers available to a larger nested call.
  Ranges nested{&team};
  assert(team.run(1, 4, 1, &nested, [](void* ctx, int, int) {
    auto& r = *static_cast<Ranges*>(ctx);
    r.calls = check(*r.team, 31, 20000, 1, true);
  }) == 1);
  assert(nested.calls == n);
  checkModes(team, n);
  for (int steps : {0, 1, 2, 97, 1000}) {
    Grid grid{};
    assert(team.repeat(Grid::rows, 20000, steps, &grid, advance) == (steps ? n : 0));
    for (int value : grid.values[steps % 2]) assert(value == steps);
  }
  for (int i = 0; i < 1000; ++i) {
    int rows = 1 + i % 9;
    assert(check(team, rows, 256, 1024, rows > 1) == std::min(n, rows));
  }
  auto host = [&] {
    for (int i = 0; i < 12; ++i) {
      RowTeam session;
      for (int j = 0; j < 40; ++j) {
        check(team, 17, 128, 1024);
        assert(check(session, 17, 128, 1024) == n);
      }
    }
  };
  std::thread a(host), b(host);
  host();
  a.join();
  b.join();
}
