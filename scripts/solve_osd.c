#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LUT_N 4096
#define LUT_MIN (-0.5)
#define LUT_MAX (1.5)
#define TOP_N 10

typedef struct {
    int u;
    double w;
} Term;

typedef struct {
    int nz;
    double obs;
    double cb;
    double mw;
    int is_int;
    Term *terms;
} Cell;

static int U, M_rs, M_mos, K_free, NW;
static double GAM, LW, LB;
static Cell *cells = NULL;
static int *active_m = NULL;
static int n_active = 0;
static double sum_w = 0.0;

static uint64_t *y_const_bits = NULL;
static uint64_t **G_bits = NULL;
static uint8_t *z0 = NULL;

static double lut[LUT_N + 2];
static uint64_t rng_s = 987654321ULL;

static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}

static inline double rand_u01(void) {
    return (xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}

static void init_lut(void) {
    double inv_g = 1.0 / GAM;
    for (int i = 0; i <= LUT_N + 1; i++) {
        double fb = LUT_MIN + (LUT_MAX - LUT_MIN) * i / LUT_N;
        double L = LW + (LB - LW) * fb;
        if (L < 1.0) L = 1.0;
        lut[i] = pow(L, inv_g);
    }
}

static inline double fb_to_srgb(double fb) {
    double pos = (fb - LUT_MIN) * (LUT_N / (LUT_MAX - LUT_MIN));
    if (pos < 0.0) pos = 0.0;
    if (pos >= LUT_N) pos = LUT_N - 1e-6;
    int idx = (int)pos;
    double frac = pos - idx;
    return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
}

static void load_problem(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror("fopen");
        exit(1);
    }
    if (fscanf(f, "%d %d %d %d %lf %lf %lf", &U, &M_rs, &M_mos, &K_free, &GAM, &LW, &LB) != 7) {
        fprintf(stderr, "Invalid problem header\n");
        exit(1);
    }
    NW = (U + 63) / 64;
    if (NW < 1) NW = 1;

    size_t buf_sz = (size_t)(U > K_free ? U : K_free) + 64;
    char *buf = (char *)malloc(buf_sz);

    int b;
    for (int r = 0; r < M_rs; r++) {
        if (fscanf(f, "%s %d", buf, &b) != 2) exit(1);
    }

    cells = (Cell *)calloc((size_t)M_mos, sizeof(Cell));
    active_m = (int *)malloc((size_t)M_mos * sizeof(int));
    for (int m = 0; m < M_mos; m++) {
        if (fscanf(f, "%lf %lf %lf %d %d", &cells[m].obs, &cells[m].cb, &cells[m].mw, &cells[m].is_int, &cells[m].nz) != 5) {
            exit(1);
        }
        if (cells[m].nz > 0) {
            cells[m].terms = (Term *)malloc((size_t)cells[m].nz * sizeof(Term));
            for (int k = 0; k < cells[m].nz; k++) {
                if (fscanf(f, "%d %lf", &cells[m].terms[k].u, &cells[m].terms[k].w) != 2) exit(1);
            }
            active_m[n_active++] = m;
        }
        sum_w += cells[m].mw;
    }

    y_const_bits = (uint64_t *)calloc((size_t)NW, sizeof(uint64_t));
    if (fscanf(f, "%s", buf) != 1) exit(1);
    for (int u = 0; u < U; u++) {
        if (buf[u] == '1') y_const_bits[u >> 6] |= (1ULL << (u & 63));
    }

    G_bits = (uint64_t **)malloc((size_t)K_free * sizeof(uint64_t *));
    for (int k = 0; k < K_free; k++) {
        G_bits[k] = (uint64_t *)calloc((size_t)NW, sizeof(uint64_t));
        if (fscanf(f, "%s", buf) != 1) exit(1);
        for (int u = 0; u < U; u++) {
            if (buf[u] == '1') G_bits[k][u >> 6] |= (1ULL << (u & 63));
        }
    }

    z0 = (uint8_t *)malloc((size_t)K_free + 1);
    if (K_free > 0) {
        if (fscanf(f, "%s", buf) != 1) exit(1);
        for (int k = 0; k < K_free; k++) z0[k] = (uint8_t)(buf[k] - '0');
    }

    free(buf);
    fclose(f);
    init_lut();
}

static inline double eval_act_mse(const uint64_t *yb, double *all_rmse_out, double *int_rmse_out) {
    double E = 0.0;
    if (all_rmse_out || int_rmse_out) {
        double all_e = 0.0, int_e = 0.0;
        int int_n = 0;
        for (int m = 0; m < M_mos; m++) {
            double fb = cells[m].cb;
            int nz = cells[m].nz;
            const Term *t = cells[m].terms;
            for (int k = 0; k < nz; k++) {
                int u = t[k].u;
                if ((yb[u >> 6] >> (u & 63)) & 1ULL) fb += t[k].w;
            }
            double d = fb_to_srgb(fb) - cells[m].obs;
            double d2 = d * d;
            all_e += d2;
            E += cells[m].mw * d2;
            if (cells[m].is_int) {
                int_e += d2;
                int_n++;
            }
        }
        if (all_rmse_out) *all_rmse_out = (M_mos > 0) ? sqrt(all_e / M_mos) : 0.0;
        if (int_rmse_out) *int_rmse_out = (int_n > 0) ? sqrt(int_e / int_n) : ((M_mos > 0) ? sqrt(all_e / M_mos) : 0.0);
        return (sum_w > 0.0) ? (E / sum_w) : 0.0;
    }
    for (int a = 0; a < n_active; a++) {
        int m = active_m[a];
        double fb = cells[m].cb;
        int nz = cells[m].nz;
        const Term *t = cells[m].terms;
        for (int k = 0; k < nz; k++) {
            int u = t[k].u;
            if ((yb[u >> 6] >> (u & 63)) & 1ULL) fb += t[k].w;
        }
        double d = fb_to_srgb(fb) - cells[m].obs;
        E += cells[m].mw * d * d;
    }
    return E;
}

typedef struct {
    double w_rmse, all_rmse, int_rmse;
    uint64_t *yb;
} Sol;
static Sol top_sols[TOP_N];
static int n_top = 0;

static void record_sol(const uint64_t *yb, const char *tag) {
    double ar = 0.0, ir = 0.0;
    double wm = eval_act_mse(yb, &ar, &ir);
    double wr = sqrt(wm);
    for (int i = 0; i < n_top; i++) {
        if (memcmp(top_sols[i].yb, yb, (size_t)NW * sizeof(uint64_t)) == 0) return;
    }
    if (n_top < TOP_N || wr < top_sols[n_top - 1].w_rmse) {
        int pos;
        if (n_top < TOP_N) {
            pos = n_top++;
            top_sols[pos].yb = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
        } else {
            pos = TOP_N - 1;
        }
        top_sols[pos].w_rmse = wr;
        top_sols[pos].all_rmse = ar;
        top_sols[pos].int_rmse = ir;
        memcpy(top_sols[pos].yb, yb, (size_t)NW * sizeof(uint64_t));
        for (int i = pos; i > 0 && top_sols[i].w_rmse < top_sols[i - 1].w_rmse; i--) {
            Sol tmp = top_sols[i];
            top_sols[i] = top_sols[i - 1];
            top_sols[i - 1] = tmp;
        }
        if (top_sols[0].w_rmse == wr) {
            printf("[%s] NEW BEST w_RMSE=%.2f int_RMSE=%.2f all_RMSE=%.2f\n", tag, wr, ir, ar);
            fflush(stdout);
        }
    }
}

static inline void xor_vec(uint64_t *dst, const uint64_t *a, const uint64_t *b) {
    for (int w = 0; w < NW; w++) dst[w] = a[w] ^ b[w];
}

static double greedy_polish(uint64_t *yb, int do_2opt) {
    double cur = eval_act_mse(yb, NULL, NULL);
    uint64_t *yi = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
    uint64_t *yij = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
    int imp = 1;
    while (imp) {
        imp = 0;
        for (int k = 0; k < K_free; k++) {
            xor_vec(yi, yb, G_bits[k]);
            double ne = eval_act_mse(yi, NULL, NULL);
            if (ne < cur - 1e-6) {
                cur = ne;
                memcpy(yb, yi, (size_t)NW * sizeof(uint64_t));
                imp = 1;
            }
        }
        if (!imp && do_2opt) {
            int max_2 = K_free < 120 ? K_free : 120;
            for (int i = 0; i < max_2; i++) {
                xor_vec(yi, yb, G_bits[i]);
                for (int j = i + 1; j < max_2; j++) {
                    xor_vec(yij, yi, G_bits[j]);
                    double ne = eval_act_mse(yij, NULL, NULL);
                    if (ne < cur - 1e-6) {
                        cur = ne;
                        memcpy(yb, yij, (size_t)NW * sizeof(uint64_t));
                        imp = 1;
                        break;
                    }
                }
                if (imp) break;
            }
        }
    }
    free(yi);
    free(yij);
    return cur;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <prob.txt> <out.txt> [max_osd] [sa_runs]\n", argv[0]);
        return 1;
    }
    int max_osd = argc > 3 ? atoi(argv[3]) : 4;
    int sa_runs = argc > 4 ? atoi(argv[4]) : 128;
    load_problem(argv[1]);

    uint64_t *yb0 = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
    memcpy(yb0, y_const_bits, (size_t)NW * sizeof(uint64_t));
    for (int k = 0; k < K_free; k++) {
        if (z0[k]) {
            for (int w = 0; w < NW; w++) yb0[w] ^= G_bits[k][w];
        }
    }
    record_sol(yb0, "OSD-0");

    if (K_free > 0 && n_active > 0) {
        double best_fast = eval_act_mse(yb0, NULL, NULL);
        uint64_t *y1 = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
        uint64_t *y2 = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
        uint64_t *y3 = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));
        uint64_t *y4 = (uint64_t *)malloc((size_t)NW * sizeof(uint64_t));

        int M3 = K_free <= 105 ? K_free : 80;
        int M4 = K_free <= 67 ? K_free : 56;
        printf("Running OSD-1..%d (K=%d, M3=%d, M4=%d)...\n", max_osd, K_free, M3, M4);

        if (max_osd >= 1) {
            for (int i = 0; i < K_free; i++) {
                xor_vec(y1, yb0, G_bits[i]);
                double e = eval_act_mse(y1, NULL, NULL);
                if (e < best_fast * 1.15 || n_top < TOP_N) {
                    if (e < best_fast) best_fast = e;
                    record_sol(y1, "OSD-1");
                }
            }
        }
        if (max_osd >= 2) {
            for (int i = 0; i < K_free; i++) {
                xor_vec(y1, yb0, G_bits[i]);
                for (int j = i + 1; j < K_free; j++) {
                    xor_vec(y2, y1, G_bits[j]);
                    double e = eval_act_mse(y2, NULL, NULL);
                    if (e < best_fast) {
                        best_fast = e;
                        record_sol(y2, "OSD-2");
                    }
                }
            }
        }
        if (max_osd >= 3) {
            for (int i = 0; i < M3; i++) {
                xor_vec(y1, yb0, G_bits[i]);
                for (int j = i + 1; j < M3; j++) {
                    xor_vec(y2, y1, G_bits[j]);
                    for (int k = j + 1; k < M3; k++) {
                        xor_vec(y3, y2, G_bits[k]);
                        double e = eval_act_mse(y3, NULL, NULL);
                        if (e < best_fast) {
                            best_fast = e;
                            record_sol(y3, "OSD-3");
                        }
                    }
                }
            }
        }
        if (max_osd >= 4) {
            for (int i = 0; i < M4; i++) {
                xor_vec(y1, yb0, G_bits[i]);
                for (int j = i + 1; j < M4; j++) {
                    xor_vec(y2, y1, G_bits[j]);
                    for (int k = j + 1; k < M4; k++) {
                        xor_vec(y3, y2, G_bits[k]);
                        for (int l = k + 1; l < M4; l++) {
                            xor_vec(y4, y3, G_bits[l]);
                            double e = eval_act_mse(y4, NULL, NULL);
                            if (e < best_fast) {
                                best_fast = e;
                                record_sol(y4, "OSD-4");
                            }
                        }
                    }
                }
            }
        }

        int init_top = n_top;
        for (int idx = 0; idx < init_top; idx++) {
            memcpy(y1, top_sols[idx].yb, (size_t)NW * sizeof(uint64_t));
            greedy_polish(y1, 1);
            record_sol(y1, "OSD+2opt");
        }

        if (sa_runs > 0) {
            printf("Running %d-restart z-SA...\n", sa_runs);
            for (int run = 0; run < sa_runs; run++) {
                rng_s = 1357924681ULL + (uint64_t)run * 1000003ULL;
                if (run < sa_runs / 2) {
                    memcpy(y1, yb0, (size_t)NW * sizeof(uint64_t));
                } else {
                    memcpy(y1, y_const_bits, (size_t)NW * sizeof(uint64_t));
                    for (int k = 0; k < K_free; k++) {
                        if (rand_u01() < 0.5) xor_vec(y1, y1, G_bits[k]);
                    }
                }
                double E = eval_act_mse(y1, NULL, NULL) / sum_w;
                int steps = 50000;
                double T0 = (run % 2 == 0) ? 1200.0 : 4000.0;
                for (int s = 0; s < steps; s++) {
                    double frac = (double)s / steps;
                    double T = T0 * pow(2.0 / T0, frac);
                    int k = (int)(xorshift64() % (uint64_t)K_free);
                    xor_vec(y2, y1, G_bits[k]);
                    double nE = eval_act_mse(y2, NULL, NULL) / sum_w;
                    double dE = nE - E;
                    if (dE <= 0.0 || rand_u01() < exp(-dE / T)) {
                        memcpy(y1, y2, (size_t)NW * sizeof(uint64_t));
                        E = nE;
                        if (E * sum_w < best_fast) {
                            best_fast = E * sum_w;
                            record_sol(y1, "z-SA");
                        }
                    }
                }
                greedy_polish(y1, 0);
                record_sol(y1, "SA+1opt");
            }
        }
        int sa_top = n_top;
        for (int idx = 0; idx < sa_top; idx++) {
            memcpy(y1, top_sols[idx].yb, (size_t)NW * sizeof(uint64_t));
            greedy_polish(y1, 1);
            record_sol(y1, "FINAL+2opt");
        }
        free(y1);
        free(y2);
        free(y3);
        free(y4);
    }

    FILE *fo = fopen(argv[2], "w");
    fprintf(fo, "%d %d\n", n_top, U);
    for (int i = 0; i < n_top; i++) {
        fprintf(fo, "%.4f %.4f %.4f ", top_sols[i].w_rmse, top_sols[i].int_rmse, top_sols[i].all_rmse);
        for (int u = 0; u < U; u++) {
            fprintf(fo, "%d", (int)((top_sols[i].yb[u >> 6] >> (u & 63)) & 1ULL));
        }
        fprintf(fo, "\n");
    }
    fclose(fo);
    printf("DONE! Top w_RMSE=%.2f (int=%.2f all=%.2f)\n",
           top_sols[0].w_rmse, top_sols[0].int_rmse, top_sols[0].all_rmse);
    return 0;
}
