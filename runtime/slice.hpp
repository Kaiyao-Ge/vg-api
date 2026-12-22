// Shared C++ / CUDA argument layout. The current count may be smaller than capacity.
#ifdef __CUDACC__
#define VG_INLINE __device__
#else
#define VG_INLINE inline
#endif
template<class T> struct Slice {
  T* data;
  int* live;
  int capacity;
  VG_INLINE int length() const { return live ? *live : capacity; }
  VG_INLINE T& operator[](int i) const { return data[i]; }
  VG_INLINE void publish(int n) const { *live = n; }
};
#undef VG_INLINE
