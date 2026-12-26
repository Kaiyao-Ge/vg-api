#pragma once
// The set and the table of the compiler. Their order is that of the program, so equal input gives equal output.
#include <deque>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace vg {
bool equal(const auto& a, const auto& b) { return a == b; }

// Both keep the order of insertion, which numbers temporaries and orders the output. References stay valid while
// entries are added. They are small, so a search looks at every entry.
template<class K = std::string_view> struct Set {
  std::deque<K> rows;

  auto begin() const { return rows.begin(); }
  auto end() const { return rows.end(); }
  size_t size() const { return rows.size(); }
  bool empty() const { return rows.empty(); }
  bool has(const K& key) const {
    for (auto& row : rows)
      if (equal(row, key)) return true;
    return false;
  }
  // Returns true if the key was new.
  bool add(const K& key) {
    if (has(key)) return false;
    rows.push_back(key);
    return true;
  }
  void add(const Set& other) {
    for (auto& key : other) add(key);
  }
  void erase(const K& key) {
    std::erase_if(rows, [&](auto& row) { return equal(row, key); });
  }
};

// A hash set, because a program can have many names.
using Names = std::unordered_set<std::string_view>;

template<class V, class K = std::string_view> struct Table {
  std::deque<std::pair<K, V>> rows;

  auto begin() { return rows.begin(); }
  auto end() { return rows.end(); }
  auto begin() const { return rows.begin(); }
  auto end() const { return rows.end(); }
  size_t size() const { return rows.size(); }
  bool empty() const { return rows.empty(); }
  const V* find(const K& key) const {
    for (auto& row : rows)
      if (equal(row.first, key)) return &row.second;
    return nullptr;
  }
  V* find(const K& key) { return const_cast<V*>(std::as_const(*this).find(key)); }
  bool has(const K& key) const { return find(key); }
  V get(const K& key, V other = {}) const {
    auto found = find(key);
    return found ? *found : other;
  }
  V& operator[](const K& key) {
    if (auto found = find(key)) return *found;
    return rows.emplace_back(key, V{}).second;
  }
  // Throws std::out_of_range if the key is missing.
  const V& at(const K& key) const {
    auto found = find(key);
    if (!found) throw std::out_of_range("Table::at");
    return *found;
  }
  V& at(const K& key) { return const_cast<V&>(std::as_const(*this).at(key)); }
  size_t index(const K& key) const {
    size_t i = 0;
    while (!equal(rows.at(i).first, key)) ++i;
    return i;
  }
  // Adds an entry only if the key is new.
  void add(const K& key, V value) {
    if (!find(key)) rows.emplace_back(key, std::move(value));
  }
  void erase(const K& key) {
    std::erase_if(rows, [&](auto& row) { return equal(row.first, key); });
  }
};
}
