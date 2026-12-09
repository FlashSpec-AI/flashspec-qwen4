// SPDX-License-Identifier: Apache-2.0
// Adapted from independent R5 probe: FP32 compute-type reduction only.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <vector>
#include <tuple>
#include <set>

namespace {
inline void ck(cublasStatus_t s, const char* msg) {
    TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, msg, " status=", static_cast<int>(s));
}

struct CandidateInfo {
    cublasLtMatmulAlgo_t algo;
    size_t ws_bytes;
    int algo_id;
    int tile_id;
    int stages_id;
    int splitk;
    int red_scheme;
    int swizzle;
    int custom_opt;
    int from_heuristic_rank; // >=0 if directly returned by heuristic, -1 if synthesized split-K
};

struct ShapeCache {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    std::vector<CandidateInfo> cands;

    ShapeCache(int m, int n, int k, size_t max_ws, int max_algos) {
        ck(cublasLtCreate(&handle), "cublasLtCreate");
        ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "DescCreate");
        cublasOperation_t tb = CUBLAS_OP_T;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "TRANSB");

        ck(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, m, k, k), "LayoutA");
        ck(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, n, k, k), "LayoutB");
        ck(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, n), "LayoutC");
        cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
        for (auto l : {a, b, c}) {
            ck(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)), "ORDER");
        }

        cublasLtMatmulPreference_t pref = nullptr;
        ck(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
        ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)), "MaxWS");

        std::vector<cublasLtMatmulHeuristicResult_t> res(max_algos);
        int count = 0;
        ck(cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, c, c, pref, max_algos, res.data(), &count), "GetHeuristic");
        cublasLtMatmulPreferenceDestroy(pref);

        auto extract = [](const cublasLtMatmulAlgo_t& alg, size_t ws, int rank) -> CandidateInfo {
            CandidateInfo info{};
            info.algo = alg;
            info.ws_bytes = ws;
            info.from_heuristic_rank = rank;
            size_t wr = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_ID, &info.algo_id, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_TILE_ID, &info.tile_id, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_STAGES_ID, &info.stages_id, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &info.splitk, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &info.red_scheme, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &info.swizzle, sizeof(int), &wr);
            cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &info.custom_opt, sizeof(int), &wr);
            return info;
        };

        std::set<std::tuple<int,int,int,int,int,int,int>> seen;
        auto push_unique = [&](const CandidateInfo& info) {
            auto key = std::make_tuple(info.algo_id, info.tile_id, info.stages_id, info.splitk, info.red_scheme, info.swizzle, info.custom_opt);
            if (info.splitk <= 4 && (info.splitk <= 1 || info.red_scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) && seen.insert(key).second) {
                cands.push_back(info);
            }
        };

        for (int i = 0; i < count; ++i) {
            if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= max_ws) {
                push_unique(extract(res[i].algo, res[i].workspaceSize, i));
            }
        }

        // Explicitly synthesize split-K variants on top-8 base algos when N or M is small/medium
        int base_limit = std::min<int>(8, static_cast<int>(cands.size()));
        int split_vals[] = {1, 2, 3, 4};
        int red_vals[] = {
            static_cast<int>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE),
        };
        for (int bi = 0; bi < base_limit; ++bi) {
            cublasLtMatmulAlgo_t base_alg = cands[bi].algo;
            for (int sk : split_vals) {
                if (sk == 1) {
                    cublasLtMatmulAlgo_t mod = base_alg;
                    int sk1 = 1;
                    int rnone = static_cast<int>(CUBLASLT_REDUCTION_SCHEME_NONE);
                    cublasLtMatmulAlgoConfigSetAttribute(&mod, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk1, sizeof(int));
                    cublasLtMatmulAlgoConfigSetAttribute(&mod, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rnone, sizeof(int));
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (cublasLtMatmulAlgoCheck(handle, op, a, b, c, c, &mod, &chk) == CUBLAS_STATUS_SUCCESS &&
                        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= max_ws) {
                        push_unique(extract(mod, chk.workspaceSize, -1));
                    }
                    continue;
                }
                for (int rsch : red_vals) {
                    cublasLtMatmulAlgo_t mod = base_alg;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&mod, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(int)) != CUBLAS_STATUS_SUCCESS) continue;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&mod, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rsch, sizeof(int)) != CUBLAS_STATUS_SUCCESS) continue;
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (cublasLtMatmulAlgoCheck(handle, op, a, b, c, c, &mod, &chk) == CUBLAS_STATUS_SUCCESS &&
                        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= max_ws) {
                        push_unique(extract(mod, chk.workspaceSize, -1));
                    }
                }
            }
        }
    }
};

struct CacheEntry { int device, m, n, k; ShapeCache* ptr; };
std::vector<CacheEntry>& cache_store() {
    static std::vector<CacheEntry>* s = new std::vector<CacheEntry>();
    return *s;
}

ShapeCache& get_cache(int m, int n, int k, int64_t max_ws, int64_t max_algos) {
    for (auto& e : cache_store()) {
        if (e.device == c10::cuda::current_device() && e.m == m && e.n == n && e.k == k) return *e.ptr;
    }
    auto* p = new ShapeCache(m, n, k, static_cast<size_t>(max_ws), static_cast<int>(max_algos));
    cache_store().push_back({c10::cuda::current_device(), m, n, k, p});
    return *p;
}
} // namespace

std::vector<std::vector<int64_t>> lt_list(int64_t m, int64_t n, int64_t k, int64_t max_ws, int64_t max_algos) {
    auto& sc = get_cache(m, n, k, max_ws, max_algos);
    std::vector<std::vector<int64_t>> out;
    out.reserve(sc.cands.size());
    for (size_t i = 0; i < sc.cands.size(); ++i) {
        const auto& c = sc.cands[i];
        out.push_back({
            static_cast<int64_t>(i),
            c.algo_id,
            c.tile_id,
            c.stages_id,
            c.splitk,
            c.red_scheme,
            static_cast<int64_t>(c.ws_bytes),
            c.from_heuristic_rank,
            c.swizzle,
            c.custom_opt,
        });
    }
    return out;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t idx, int64_t max_ws, int64_t max_algos) {
    c10::cuda::CUDAGuard guard(x.device());
    int m = x.size(0), n = w.size(0), k = x.size(1);
    auto& sc = get_cache(m, n, k, max_ws, max_algos);
    TORCH_CHECK(idx >= 0 && idx < static_cast<int64_t>(sc.cands.size()), "bad idx");
    float alpha = 1.0f, beta = 0.0f;
    ck(cublasLtMatmul(
        sc.handle, sc.op, &alpha,
        x.data_ptr(), sc.a,
        w.data_ptr(), sc.b,
        &beta,
        out.data_ptr(), sc.c,
        out.data_ptr(), sc.c,
        &sc.cands[idx].algo,
        ws.data_ptr(), ws.numel(),
        at::cuda::getCurrentCUDAStream().stream()
    ), "cublasLtMatmul");
}

int64_t lt_version() { return static_cast<int64_t>(cublasLtGetVersion()); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lt_list", &lt_list);
    m.def("lt_run", &lt_run);
    m.def("lt_version", &lt_version);
}
