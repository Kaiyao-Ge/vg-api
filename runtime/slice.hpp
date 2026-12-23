#pragma once

// The current count may be smaller than capacity.
template<class T> struct Slice {
  T* data;
  int* live;
  int capacity;
  int length() const { return live ? *live : capacity; }
  T& operator[](int i) const { return data[i]; }
  void publish(int n) const { *live = n; }
};
