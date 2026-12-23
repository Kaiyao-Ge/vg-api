// NVRTC default options. Each block contains 256 threads.
extern "C" __global__ void axpy(const float* a, float* b, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) b[i]=a[i]*1.5f+b[i]*0.5f;
}

extern "C" __global__ void stencil(const float* p, float* q, int h, int w) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=h*w) return;
    int y=i/w, x=i-y*w;
    float s=0;
    if (x>0) s+=p[i-1];
    if (x+1<w) s+=p[i+1];
    if (y>0) s+=p[i-w];
    if (y+1<h) s+=p[i+w];
    q[i]=s*0.25f;
}

extern "C" __global__ void matmul(const float* a, const float* b, float* c, int k, int n, int len) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=len) return;
    int row=i/n, col=i-row*n;
    float v=0;
    for (int j=0; j<k; ++j) v+=a[row*k+j]*b[j*n+col];
    c[i]=v;
}

extern "C" __global__ void isum(const int* a, int* out, int n) {
    __shared__ int s[256];
    int t=threadIdx.x, v=0;
    for (int i=blockIdx.x*1024+t; i<n && i<(blockIdx.x+1)*1024; i+=256) v+=a[i];
    s[t]=v;
    for (int d=128; d; d>>=1) {
        __syncthreads();
        if (t<d) s[t]+=s[t+d];
    }
    if (!t) out[blockIdx.x]=s[0];
}

extern "C" __global__ void scan(const int* a, int* out, int* sums, int n) {
    __shared__ int s[2][256];
    int t=threadIdx.x, i=blockIdx.x*256+t, r=0;
    s[0][t]=i<n ? a[i] : 0;
    for (int d=1; d<256; d<<=1) {
        __syncthreads();
        s[1-r][t]=s[r][t]+(t>=d ? s[r][t-d] : 0);
        r=1-r;
    }
    if (i<n) out[i]=s[r][t];
    if (t==255) sums[blockIdx.x]=s[r][t];
}

extern "C" __global__ void add(int* out, const int* sums, int n) {
    int b=blockIdx.x, i=b*256+threadIdx.x;
    if (b && i<n) out[i]+=sums[b-1];
}

extern "C" __global__ void hist(const int* a, int* bins, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) atomicAdd(bins+a[i],1);
}

struct Body { float x,y,z,m,vx,vy,vz; };
extern "C" __global__ void nbody(const Body* p, Body* q, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Body s=p[i];
    float ax=0, ay=0, az=0;
    for (int j=0; j<n; ++j) {
        float dx=p[j].x-s.x, dy=p[j].y-s.y, dz=p[j].z-s.z;
        float d=dx*dx+dy*dy+dz*dz+0.01f;
        float f=p[j].m/(d*sqrtf(d));
        ax+=dx*f;
        ay+=dy*f;
        az+=dz*f;
    }
    s.vx+=ax*0.001f;
    s.vy+=ay*0.001f;
    s.vz+=az*0.001f;
    s.x+=s.vx*0.001f;
    s.y+=s.vy*0.001f;
    s.z+=s.vz*0.001f;
    q[i]=s;
}
