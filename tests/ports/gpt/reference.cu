// Drives the CUDA version of llm.c. The upstream files have the changes of llmc-cuda.patch, see cuda.sh.
// main MODE FOLDER B ... as in reference.c, with the modes train, step, update and time.
// Every step uploads its batch, reads the loss back and waits for the GPU three times, as the upstream functions do.
#define TESTING
#include "train_gpt2.cu"
#include <time.h>

static GPT2 model;
static int updates, B, T;

static void* readAll(const char* path, size_t* count) {
    FILE* f = fopenCheck(path, "rb");
    fseek(f, 0, SEEK_END);
    *count = ftell(f)/4;
    rewind(f);
    void* data = mallocCheck(*count*4);
    freadCheck(data, 4, *count, f);
    fcloseCheck(f);
    return data;
}

static void append(FILE* f, const void* device) {
    float* data = (float*)mallocCheck(model.num_parameters*4);
    cudaCheck(cudaMemcpy(data, device, model.num_parameters*4, cudaMemcpyDeviceToHost));
    fwriteCheck(data, 4, model.num_parameters, f);
    free(data);
}

static FILE* create(const char* folder, const char* name) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", folder, name);
    return fopenCheck(path, "wb");
}

static void saveState(const char* folder, const char* name) {
    GPT2Config c = model.config;
    float head[12] = {27001, 1, (float)B, (float)T, (float)c.channels, (float)c.num_heads, (float)c.num_layers,
        (float)c.vocab_size, (float)c.padded_vocab_size, (float)model.num_parameters, (float)updates, (float)updates};
    FILE* f = create(folder, name);
    fwriteCheck(head, 4, 12, f);
    append(f, model.params_memory);
    append(f, model.m_memory);
    append(f, model.v_memory);
    fcloseCheck(f);
}

static void loadState(const char* path) {
    size_t n, P = model.num_parameters;
    float* a = (float*)readAll(path, &n);
    if (n != 12+3*P || a[0] != 27001 || a[9] != P) exit(1);
    updates = (int)a[10];
    cudaCheck(cudaMemcpy(model.params_memory, a+12, P*4, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(model.m_memory, a+12+P, P*4, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(model.v_memory, a+12+2*P, P*4, cudaMemcpyHostToDevice));
    free(a);
}

static void update() {
    gpt2_update(&model, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f, ++updates, &multi_gpu_config);
}

// One training step. With out, the gradients and the state are written there.
static float step(int* batch, const char* out) {
    gpt2_forward(&model, batch, B, T);
    gpt2_backward_and_reduce(&model, batch, batch+B*T, 1, 0);
    if (out) {
        FILE* f = create(out, "grads");
        append(f, model.grads_memory);
        fcloseCheck(f);
    }
    update();
    if (out) saveState(out, "state");
    return model.mean_loss;
}

// The first element of each of the 16 parameter arrays, with its m and v
static float sample() {
    float s = 0, x;
    size_t at = 0;
    for (int i = 0; i < 16; at += model.param_elements[i++])
        for (float* a : {(float*)model.params_memory, model.m_memory, model.v_memory}) {
            cudaCheck(cudaMemcpy(&x, a+at, 4, cudaMemcpyDeviceToHost));
            s += x;
        }
    return s;
}

static double now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e6 + t.tv_nsec/1e3;
}

int main(int argc, char** argv) {
    char path[1024];
    const char* mode = argv[1];
    B = atoi(argv[3]);
    multi_gpu_config = multi_gpu_config_init(1, 0, 1, NULL, NULL, NULL);
    common_start(false);
    gpt2_init_common(&model);
    // The weights are 32-bit floats already, so there is no second copy of them.
    model.use_master_weights = 0;
    model.init_state = false;
    snprintf(path, sizeof path, "%s/init.bin", argv[2]);
    gpt2_build_from_checkpoint(&model, path);
    T = model.config.max_seq_len;
    set_zero_configs(&multi_gpu_config, 0, model.num_parameters);
    gpt2_allocate_state(&model, B, T);
    snprintf(path, sizeof path, "%s/state0.f32", argv[2]);
    loadState(path);
    size_t count;
    snprintf(path, sizeof path, "%s/train.i32", argv[2]);
    int* data = (int*)readAll(path, &count);
    int batches = count/(2*B*T);
    if (!strcmp(mode, "train")) {
        int steps = atoi(argv[4]);
        const char* out = argv[5];
        int* val = NULL;
        size_t vals = 0;
        snprintf(path, sizeof path, "%s/val.i32", argv[2]);
        if (!access(path, 0)) val = (int*)readAll(path, &vals);
        vals /= 2*B*T;
        FILE* losses = create(out, "losses");
        FILE* points = create(out, "val");
        for (int u = 0; u <= steps; u++) {
            if (u) {
                snprintf(path, sizeof path, "%s/%d", out, u);
                float loss = step(data+(size_t)(u-1)%batches*2*B*T, u == 1 || u == 10 ? path : NULL);
                fwriteCheck(&loss, 4, 1, losses);
            }
            if (vals && (u == 0 || u == 10 || u == 100 || u == 500 || u == 1000)) {
                float sum = 0;
                for (size_t k = 0; k < vals; k++) sum += gpt2_validate(&model, val+k*2*B*T, val+k*2*B*T+B*T, B, T);
                printf("validation %d %.6f\n", u, sum/vals);
                float point[] = {(float)u, sum/vals};
                fwriteCheck(point, 4, 2, points);
            }
        }
        fcloseCheck(losses);
        fcloseCheck(points);
        snprintf(path, sizeof path, "state%d", steps);
        saveState(out, path);
        printf("first batch after training %.6f\n", gpt2_validate(&model, data, data+B*T, B, T));
    } else if (!strcmp(mode, "step")) {
        loadState(argv[4]);
        step(argc > 6 ? (int*)readAll(argv[6], &count) : data+(size_t)updates%batches*2*B*T, argv[5]);
    } else if (!strcmp(mode, "update")) {
        loadState(argv[4]);
        float* grads = (float*)readAll(argv[5], &count);
        cudaCheck(cudaMemcpy(model.grads_memory, grads, count*4, cudaMemcpyHostToDevice));
        update();
        saveState(argv[6], "state");
    } else if (!strcmp(mode, "time")) {
        double t = 0;
        for (int u = 0; u < 60; u++) {
            if (u == 10) t = now();
            step(data, NULL);
        }
        t = now()-t;
        printf("%.0f %.6f %.6g\n", t, model.mean_loss, sample());
    }
    gpt2_free(&model);
    common_free(model);
}
