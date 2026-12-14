#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/metal_backend.hpp>
#include <sad/models/damp.hpp>
#include <sad/models/exact_storm.hpp>
#include <sad/models/expose.hpp>
#include <sad/models/half_space_trees.hpp>
#include <sad/models/knn_cad.hpp>
#include <sad/models/loda.hpp>
#include <sad/models/online_isolation_forest.hpp>
#include <sad/models/rrcf.hpp>
#include <sad/models/rs_hash.hpp>
#include <sad/models/sand.hpp>
#include <sad/models/stream_km_plusplus.hpp>
#include <sad/models/univariate.hpp>
#include <sad/models/xstream.hpp>
#include <sad/rng.hpp>
#include <sad/simd.hpp>
#include <sad/transforms/conformal_calibrator.hpp>
#include <sad/transforms/drain_log_parser.hpp>
#include <sad/transforms/one_shot_stl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Arr1DConstF64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Arr2DConstF64 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Arr1DConstU32 = nb::ndarray<const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Arr2DConstU32 = nb::ndarray<const std::uint32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Arr1DConstU64 = nb::ndarray<const std::uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Arr2DConstU64 = nb::ndarray<const std::uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Arr2DConstF32 = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

using Numpy1DF64 = nb::ndarray<nb::numpy, double, nb::ndim<1>>;
using Numpy2DF64 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;
using Numpy2DU32 = nb::ndarray<nb::numpy, std::uint32_t, nb::ndim<2>>;
using Numpy1DU32 = nb::ndarray<nb::numpy, std::uint32_t, nb::ndim<1>>;
using Numpy1DU64 = nb::ndarray<nb::numpy, std::uint64_t, nb::ndim<1>>;
using Numpy2DF32 = nb::ndarray<nb::numpy, float, nb::ndim<2>>;

std::vector<std::size_t> u64_ptr_to_size_vec(const std::uint64_t* ptr, std::size_t n) {
    std::vector<std::size_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::size_t>(ptr[i]);
    }
    return out;
}

sad::models::SubtractedStat parse_subtracted_stat_obj(const nb::object& obj) {
    if (nb::isinstance<sad::models::SubtractedStat>(obj)) {
        return nb::cast<sad::models::SubtractedStat>(obj);
    }
    if (nb::isinstance<nb::str>(obj)) {
        const std::string s = nb::cast<std::string>(obj);
        if (s == "mean") {
            return sad::models::SubtractedStat::Mean;
        }
        if (s == "median") {
            return sad::models::SubtractedStat::Median;
        }
    }
    throw sad::SadException(
        sad::SadError::InvalidArgument,
        "StandardAbsoluteDeviation subtracted_statistic must be 'mean', 'median', or SubtractedStat");
}

sad::models::GrowthCriterion parse_growth_criterion_obj(const nb::object& obj) {
    if (nb::isinstance<sad::models::GrowthCriterion>(obj)) {
        return nb::cast<sad::models::GrowthCriterion>(obj);
    }
    if (nb::isinstance<nb::str>(obj)) {
        return sad::models::parse_growth_criterion(nb::cast<std::string>(obj));
    }
    throw sad::SadException(
        sad::SadError::InvalidArgument,
        "OnlineIsolationForest growth_criterion must be 'adaptive', 'fixed', or GrowthCriterion");
}

sad::ThreadPool& global_thread_pool() {
    static sad::ThreadPool pool;
    return pool;
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> make_numpy_1d(
    std::unique_ptr<T[]> data, std::size_t n) {
    T* raw = data.release();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(raw, {n}, owner);
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> make_numpy_2d(
    std::unique_ptr<T[]> data, std::size_t rows, std::size_t cols) {
    T* raw = data.release();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(raw, {rows, cols}, owner);
}

nb::bytes vector_to_bytes(const std::vector<std::uint8_t>& blob) {
    return nb::bytes(reinterpret_cast<const char*>(blob.data()), blob.size());
}

std::span<const std::uint8_t> bytes_to_span(const nb::bytes& b) noexcept {
    return std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(b.c_str()), b.size());
}

std::span<const double> view_1d_f64(const Arr1DConstF64& arr) noexcept {
    return std::span<const double>(arr.data(), arr.shape(0));
}

template <typename Model>
nb::bytes bind_save_snapshot(const Model& self) {
    std::vector<std::uint8_t> blob;
    {
        nb::gil_scoped_release release;
        blob = self.save_snapshot();
    }
    return vector_to_bytes(blob);
}

template <typename Model>
void bind_load_snapshot(Model& self, const nb::bytes& blob) {
    const auto span = bytes_to_span(blob);
    nb::gil_scoped_release release;
    self.load_snapshot(span);
}

}  // namespace

NB_MODULE(_pysad_cpp, m) {
    m.doc() = "pysad-cpp native C++20/23 streaming anomaly detection kernels (nanobind)";

    // Translate sad::SadException to Python ValueError or RuntimeError cleanly.
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const sad::SadException& e) {
            switch (e.code()) {
                case sad::SadError::ConcurrentAccess:
                case sad::SadError::OutOfMemory:
                case sad::SadError::BackendUnavailable:
                case sad::SadError::MetalExecutionFailed:
                    PyErr_SetString(PyExc_RuntimeError, e.what());
                    return;
                default:
                    PyErr_SetString(PyExc_ValueError, e.what());
                    return;
            }
        }
    });

    // =========================================================================
    // SIMD & Metal Hardware Control
    // =========================================================================
    nb::enum_<sad::SimdMode>(m, "SimdMode")
        .value("Auto", sad::SimdMode::Auto)
        .value("Scalar", sad::SimdMode::Scalar)
        .value("Neon", sad::SimdMode::Neon)
        .value("Avx2", sad::SimdMode::Avx2)
        .value("Avx512", sad::SimdMode::Avx512)
        .value("Accelerate", sad::SimdMode::Accelerate);

    m.def("set_simd_mode", &sad::set_simd_mode, "mode"_a);
    m.def("active_simd_mode", &sad::active_simd_mode);
    m.def("detect_cpu_simd_mode", &sad::detect_cpu_simd_mode);
    m.def("is_simd_mode_supported", &sad::is_simd_mode_supported, "mode"_a);

    m.def("metal_available", []() -> bool {
        return sad::MetalBackend::instance().is_available();
    });

    m.def("metal_device_name", []() -> std::string {
        return sad::MetalBackend::instance().device_info().name;
    });

    m.def(
        "metal_matmul_nt_f32",
        [](const Arr2DConstF32& X, const Arr2DConstF32& W) -> Numpy2DF32 {
            const std::size_t B = X.shape(0);
            const std::size_t D = X.shape(1);
            const std::size_t M = W.shape(0);
            if (W.shape(1) != D) {
                throw sad::SadException(
                    sad::SadError::DimensionMismatch,
                    "metal_matmul_nt_f32: X.shape[1] != W.shape[1]");
            }
            std::size_t out_elems = 0;
            if (!sad::checked_mul(B, M, out_elems)) {
                throw sad::SadException(sad::SadError::Overflow, "metal_matmul_nt_f32 output overflow");
            }
            auto out = std::make_unique<float[]>(out_elems);
            const float* xp = X.data();
            const float* wp = W.data();
            {
                nb::gil_scoped_release release;
                (void)sad::metal_matmul_nt_f32(xp, wp, out.get(), B, M, D);
            }
            return make_numpy_2d(std::move(out), B, M);
        },
        "X"_a,
        "W"_a);

    m.def(
        "metal_cdist_count_le_f32",
        [](const Arr2DConstF32& window, const Arr2DConstF32& queries, float radius_sq) -> Numpy1DU32 {
            const std::size_t W = window.shape(0);
            const std::size_t D = window.shape(1);
            const std::size_t B = queries.shape(0);
            if (queries.shape(1) != D) {
                throw sad::SadException(
                    sad::SadError::DimensionMismatch,
                    "metal_cdist_count_le_f32: window.shape[1] != queries.shape[1]");
            }
            auto out = std::make_unique<std::uint32_t[]>(B);
            const float* wp = window.data();
            const float* qp = queries.data();
            {
                nb::gil_scoped_release release;
                (void)sad::metal_cdist_count_le_f32(wp, W, qp, B, D, radius_sq, out.get());
            }
            return make_numpy_1d(std::move(out), B);
        },
        "window"_a,
        "queries"_a,
        "radius_sq"_a);

    // =========================================================================
    // ReplayRng (Tier-2 Structural Equivalence Proofs)
    // =========================================================================
    nb::class_<sad::ReplayRng> replay_cls(m, "ReplayRng");
    nb::enum_<sad::ReplayRng::Mode>(replay_cls, "Mode")
        .value("TaggedOrder", sad::ReplayRng::Mode::TaggedOrder)
        .value("TypedQueues", sad::ReplayRng::Mode::TypedQueues);

    replay_cls
        .def(nb::init<sad::ReplayRng::Mode>(), "mode"_a = sad::ReplayRng::Mode::TaggedOrder)
        .def("push_u64", &sad::ReplayRng::push_u64, "value"_a)
        .def("push_uniform", &sad::ReplayRng::push_uniform, "value"_a)
        .def("push_uniform_range", &sad::ReplayRng::push_uniform_range, "value"_a)
        .def("push_normal", &sad::ReplayRng::push_normal, "value"_a)
        .def("push_gumbel", &sad::ReplayRng::push_gumbel, "value"_a)
        .def("push_int", &sad::ReplayRng::push_int, "value"_a)
        .def(
            "push_perm",
            [](sad::ReplayRng& self, const std::vector<std::uint32_t>& perm) {
                self.push_perm(std::span<const std::uint32_t>(perm.data(), perm.size()));
            },
            "perm"_a)
        .def(
            "push_uniforms",
            [](sad::ReplayRng& self, const std::vector<double>& vals) {
                self.push_uniforms(std::span<const double>(vals.data(), vals.size()));
            },
            "vals"_a)
        .def(
            "push_normals",
            [](sad::ReplayRng& self, const std::vector<double>& vals) {
                self.push_normals(std::span<const double>(vals.data(), vals.size()));
            },
            "vals"_a)
        .def(
            "push_gumbels",
            [](sad::ReplayRng& self, const std::vector<double>& vals) {
                self.push_gumbels(std::span<const double>(vals.data(), vals.size()));
            },
            "vals"_a)
        .def(
            "push_ints",
            [](sad::ReplayRng& self, const std::vector<std::int64_t>& vals) {
                self.push_ints(std::span<const std::int64_t>(vals.data(), vals.size()));
            },
            "vals"_a)
        .def("remaining", &sad::ReplayRng::remaining)
        .def("assert_exhausted", &sad::ReplayRng::assert_exhausted);

    // =========================================================================
    // CppLODA
    // =========================================================================
    nb::class_<sad::models::LODA>(m, "CppLODA")
        .def(
            nb::init<std::size_t, std::size_t, std::size_t, std::uint64_t, bool, std::size_t>(),
            "num_bins"_a = 10,
            "num_random_cuts"_a = 100,
            "window_size"_a = 256,
            "seed"_a = 0,
            "use_metal_f32"_a = false,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::LODA& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                if (self.num_random_cuts() > 128 || sp.size() > 64) {
                    nb::gil_scoped_release release;
                    self.fit_partial(sp);
                } else {
                    self.fit_partial(sp);
                }
            },
            "x"_a)
        .def(
            "score_partial",
            [](sad::models::LODA& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                if (self.num_random_cuts() > 128 || sp.size() > 64) {
                    nb::gil_scoped_release release;
                    return self.score_partial(sp);
                }
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::LODA& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                if (self.num_random_cuts() > 128 || sp.size() > 64) {
                    nb::gil_scoped_release release;
                    return self.fit_score_partial(sp);
                }
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "explain_partial",
            [](sad::models::LODA& self, const Arr1DConstF64& x) -> Numpy1DF64 {
                const auto sp = view_1d_f64(x);
                const std::size_t d = sp.size();
                auto out = std::make_unique<double[]>(d);
                {
                    nb::gil_scoped_release release;
                    self.explain_partial(sp, std::span<double>(out.get(), d));
                }
                return make_numpy_1d(std::move(out), d);
            },
            "x"_a)
        .def(
            "score_explain_partial",
            [](sad::models::LODA& self, const Arr1DConstF64& x) -> std::tuple<double, Numpy1DF64> {
                const auto sp = view_1d_f64(x);
                const std::size_t d = sp.size();
                auto out = std::make_unique<double[]>(d);
                double score = 0.0;
                {
                    nb::gil_scoped_release release;
                    score = self.score_explain_partial(sp, std::span<double>(out.get(), d));
                }
                return std::make_tuple(score, make_numpy_1d(std::move(out), d));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::LODA& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                if (n == 0) {
                    return;
                }
                std::vector<double> discard(n);
                self.fit_score_batch(xp, n, d, discard.data());
            },
            "X"_a)
        .def(
            "score_batch",
            [](sad::models::LODA& self, const Arr2DConstF64& X, bool opt_in_metal_f32) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, d, out.get(), opt_in_metal_f32);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a,
            "opt_in_metal_f32"_a = false)
        .def(
            "fit_score_batch",
            [](sad::models::LODA& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "init_with_replay",
            [](sad::models::LODA& self, sad::ReplayRng& rng, std::size_t num_features) {
                self.init_with_rng(rng, num_features);
            },
            "rng"_a,
            "num_features"_a)
        .def(
            "set_projections_for_replay",
            [](sad::models::LODA& self, const Arr2DConstF64& proj) {
                self.set_projections_for_replay(proj.data(), proj.shape(0), proj.shape(1));
            },
            "proj"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::LODA>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::LODA>, "blob"_a)
        .def_prop_ro("num_bins", &sad::models::LODA::num_bins)
        .def_prop_ro("num_random_cuts", &sad::models::LODA::num_random_cuts)
        .def_prop_ro("window_size", &sad::models::LODA::window_size)
        .def_prop_ro("num_features", &sad::models::LODA::num_features)
        .def_prop_ro("is_initialized", &sad::models::LODA::is_initialized)
        .def_prop_ro("projections", [](const sad::models::LODA& self) -> Numpy2DF64 {
            const auto sp = self.projections();
            const std::size_t rows = self.is_initialized() ? self.num_random_cuts() : 0;
            const std::size_t cols = self.is_initialized() ? self.num_features() : 0;
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            }
            return make_numpy_2d(std::move(out), rows, cols);
        });

    // =========================================================================
    // CppHalfSpaceTrees
    // =========================================================================
    nb::class_<sad::models::HalfSpaceTrees>(m, "CppHalfSpaceTrees")
        .def(
            "__init__",
            [](sad::models::HalfSpaceTrees* self,
               const Arr1DConstF64& feature_mins,
               const Arr1DConstF64& feature_maxes,
               std::size_t window_size,
               std::size_t num_trees,
               std::size_t max_depth,
               bool random_work_space,
               std::uint64_t seed,
               std::size_t max_bytes) {
                new (self) sad::models::HalfSpaceTrees(
                    view_1d_f64(feature_mins),
                    view_1d_f64(feature_maxes),
                    window_size,
                    num_trees,
                    max_depth,
                    random_work_space,
                    seed,
                    max_bytes);
            },
            "feature_mins"_a,
            "feature_maxes"_a,
            "window_size"_a = 250,
            "num_trees"_a = 25,
            "max_depth"_a = 15,
            "random_work_space"_a = true,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::HalfSpaceTrees& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                if (self.num_trees() >= 64) {
                    nb::gil_scoped_release release;
                    self.fit_partial(sp);
                } else {
                    self.fit_partial(sp);
                }
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::HalfSpaceTrees& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                if (self.num_trees() >= 64) {
                    nb::gil_scoped_release release;
                    return self.score_partial(sp);
                }
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::HalfSpaceTrees& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                if (self.num_trees() >= 64) {
                    nb::gil_scoped_release release;
                    return self.fit_score_partial(sp);
                }
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "explain_partial",
            [](const sad::models::HalfSpaceTrees& self, const Arr1DConstF64& x) -> Numpy1DF64 {
                const auto sp = view_1d_f64(x);
                const std::size_t d = self.num_dimensions();
                auto out = std::make_unique<double[]>(d);
                if (self.num_trees() >= 64) {
                    nb::gil_scoped_release release;
                    self.explain_partial(sp, std::span<double>(out.get(), d));
                } else {
                    self.explain_partial(sp, std::span<double>(out.get(), d));
                }
                return make_numpy_1d(std::move(out), d);
            },
            "x"_a)
        .def(
            "score_explain_partial",
            [](const sad::models::HalfSpaceTrees& self,
               const Arr1DConstF64& x) -> std::tuple<double, Numpy1DF64> {
                const auto sp = view_1d_f64(x);
                const std::size_t d = self.num_dimensions();
                auto out = std::make_unique<double[]>(d);
                double score = 0.0;
                {
                    nb::gil_scoped_release release;
                    score = self.score_explain_partial(sp, std::span<double>(out.get(), d));
                }
                return std::make_tuple(score, make_numpy_1d(std::move(out), d));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::HalfSpaceTrees& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(std::span<const double>(xp + i * d, d));
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::HalfSpaceTrees& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    sad::ThreadPool* pool =
                        (n >= 16 || self.num_trees() >= 64) ? &global_thread_pool() : nullptr;
                    self.score_batch(xp, n, d, out.get(), pool);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::HalfSpaceTrees& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    sad::ThreadPool* pool =
                        (self.num_trees() >= 64) ? &global_thread_pool() : nullptr;
                    self.fit_score_batch(xp, n, d, out.get(), pool);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "init_with_replay",
            [](sad::models::HalfSpaceTrees& self, sad::ReplayRng& rng) {
                self.init_with_rng(rng);
            },
            "rng"_a)
        .def(
            "set_tree_params_for_replay",
            [](sad::models::HalfSpaceTrees& self,
               const Arr2DConstU32& split_atts,
               const Arr2DConstF64& split_values) {
                if (split_atts.shape(0) != split_values.shape(0) ||
                    split_atts.shape(1) != split_values.shape(1)) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "HalfSpaceTrees split_atts and split_values shapes must match");
                }
                const std::size_t n = split_atts.shape(0) * split_atts.shape(1);
                self.set_tree_params_for_replay(
                    std::span<const std::uint32_t>(split_atts.data(), n),
                    std::span<const double>(split_values.data(), n));
            },
            "split_atts"_a,
            "split_values"_a)
        .def(
            "set_tree_params_for_replay",
            [](sad::models::HalfSpaceTrees& self,
               const Arr1DConstU32& split_atts,
               const Arr1DConstF64& split_values) {
                self.set_tree_params_for_replay(
                    std::span<const std::uint32_t>(split_atts.data(), split_atts.shape(0)),
                    std::span<const double>(split_values.data(), split_values.shape(0)));
            },
            "split_atts"_a,
            "split_values"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::HalfSpaceTrees>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::HalfSpaceTrees>, "blob"_a)
        .def_prop_ro("window_size", &sad::models::HalfSpaceTrees::window_size)
        .def_prop_ro("num_trees", &sad::models::HalfSpaceTrees::num_trees)
        .def_prop_ro("max_depth", &sad::models::HalfSpaceTrees::max_depth)
        .def_prop_ro("num_dimensions", &sad::models::HalfSpaceTrees::num_dimensions)
        .def_prop_ro("step", &sad::models::HalfSpaceTrees::step)
        .def_prop_ro("is_first_window", &sad::models::HalfSpaceTrees::is_first_window)
        .def_prop_ro("split_atts", [](const sad::models::HalfSpaceTrees& self) -> Numpy2DU32 {
            const auto sp = self.split_atts();
            auto out = std::make_unique<std::uint32_t[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint32_t));
            }
            return make_numpy_2d(std::move(out), self.num_trees(), self.num_splits_per_tree());
        })
        .def_prop_ro("split_values", [](const sad::models::HalfSpaceTrees& self) -> Numpy2DF64 {
            const auto sp = self.split_values();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            }
            return make_numpy_2d(std::move(out), self.num_trees(), self.num_splits_per_tree());
        });

    // =========================================================================
    // CppRobustRandomCutForest
    // =========================================================================
    nb::class_<sad::models::RobustRandomCutForest>(m, "CppRobustRandomCutForest")
        .def(
            nb::init<std::size_t, std::size_t, std::size_t, double, std::uint64_t, std::size_t>(),
            "num_trees"_a = 100,
            "shingle_size"_a = 1,
            "tree_size"_a = 256,
            "time_decay"_a = 0.0,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::RobustRandomCutForest& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::RobustRandomCutForest& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::RobustRandomCutForest& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_partial_with_replay",
            [](sad::models::RobustRandomCutForest& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "score_partial_with_replay",
            [](const sad::models::RobustRandomCutForest& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_batch",
            [](sad::models::RobustRandomCutForest& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(std::span<const double>(xp + i * d, d));
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::RobustRandomCutForest& self,
               const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::RobustRandomCutForest& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::RobustRandomCutForest>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::RobustRandomCutForest>, "blob"_a)
        .def_prop_ro("num_trees", &sad::models::RobustRandomCutForest::num_trees)
        .def_prop_ro("shingle_size", &sad::models::RobustRandomCutForest::shingle_size)
        .def_prop_ro("tree_size", &sad::models::RobustRandomCutForest::tree_size)
        .def_prop_ro("time_decay", &sad::models::RobustRandomCutForest::time_decay)
        .def_prop_ro("index", &sad::models::RobustRandomCutForest::index)
        .def_prop_ro("live_nodes", &sad::models::RobustRandomCutForest::live_nodes);

    // =========================================================================
    // CppExactStorm
    // =========================================================================
    nb::class_<sad::models::ExactStorm>(m, "CppExactStorm")
        .def(
            nb::init<std::size_t, std::optional<double>, std::size_t, double, std::size_t, std::size_t>(),
            "window_size"_a = 10000,
            "max_radius"_a = std::nullopt,
            "calibration_size"_a = 256,
            "outlier_fraction"_a = 0.05,
            "max_neighbors_cap"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::ExactStorm& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::ExactStorm& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::ExactStorm& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::ExactStorm& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(std::span<const double>(xp + i * d, d));
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::ExactStorm& self,
               const Arr2DConstF64& X,
               bool opt_in_metal_f32) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, d, out.get(), opt_in_metal_f32);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a,
            "opt_in_metal_f32"_a = false)
        .def(
            "fit_score_batch",
            [](sad::models::ExactStorm& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::ExactStorm>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::ExactStorm>, "blob"_a)
        .def_prop_ro("window_size", &sad::models::ExactStorm::window_size)
        .def_prop_ro("count", &sad::models::ExactStorm::count)
        .def_prop_ro("num_features", &sad::models::ExactStorm::num_features)
        .def_prop_ro("radius", &sad::models::ExactStorm::radius)
        .def_prop_ro("max_neighbors_cap", &sad::models::ExactStorm::max_neighbors_cap);

    // =========================================================================
    // CppPEWMA (sub-2us single-point: GIL held; batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::PEWMA>(m, "CppPEWMA")
        .def(
            nb::init<double, double, std::size_t>(),
            "alpha"_a = 0.99,
            "beta"_a = 1.0,
            "training_period"_a = 14)
        .def(
            "fit_partial",
            [](sad::models::PEWMA& self, double x) { self.fit_partial(x); },
            "x"_a)
        .def(
            "fit_partial",
            [](sad::models::PEWMA& self, const Arr1DConstF64& x) {
                self.fit_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::PEWMA& self, double x) -> double {
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::PEWMA& self, const Arr1DConstF64& x) -> double {
                return self.score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::PEWMA& self, double x) -> double {
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::PEWMA& self, const Arr1DConstF64& x) -> double {
                return self.fit_score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::PEWMA& self, const Arr1DConstF64& X) {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(xp[i]);
                }
            },
            "X"_a)
        .def(
            "fit_batch",
            [](sad::models::PEWMA& self, const Arr2DConstF64& X) {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "PEWMA is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(xp[i]);
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::PEWMA& self, const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::PEWMA& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "PEWMA is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::PEWMA& self, const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::PEWMA& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "PEWMA is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::PEWMA>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::PEWMA>, "blob"_a)
        .def_prop_ro("alpha", &sad::models::PEWMA::alpha)
        .def_prop_ro("beta", &sad::models::PEWMA::beta)
        .def_prop_ro("training_period", &sad::models::PEWMA::training_period)
        .def_prop_ro("count", &sad::models::PEWMA::count)
        .def_prop_ro("s1", &sad::models::PEWMA::s1)
        .def_prop_ro("s2", &sad::models::PEWMA::s2);

    // =========================================================================
    // CppMedianAbsoluteDeviation (sub-2us single-point: GIL held; batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::MedianAbsoluteDeviation>(m, "CppMedianAbsoluteDeviation")
        .def(
            nb::init<std::size_t, bool, double, std::size_t>(),
            "window_size"_a = 500,
            "absolute"_a = true,
            "b"_a = 1.4826,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::MedianAbsoluteDeviation& self, double x) { self.fit_partial(x); },
            "x"_a)
        .def(
            "fit_partial",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr1DConstF64& x) {
                self.fit_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::MedianAbsoluteDeviation& self, double x) -> double {
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::MedianAbsoluteDeviation& self, const Arr1DConstF64& x) -> double {
                return self.score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::MedianAbsoluteDeviation& self, double x) -> double {
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr1DConstF64& x) -> double {
                return self.fit_score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr1DConstF64& X) {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(xp[i]);
                }
            },
            "X"_a)
        .def(
            "fit_batch",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr2DConstF64& X) {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "MedianAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(xp[i]);
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::MedianAbsoluteDeviation& self,
               const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::MedianAbsoluteDeviation& self,
               const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "MedianAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::MedianAbsoluteDeviation& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "MedianAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::MedianAbsoluteDeviation>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::MedianAbsoluteDeviation>, "blob"_a)
        .def_prop_ro("window_size", &sad::models::MedianAbsoluteDeviation::window_size)
        .def_prop_ro("count", &sad::models::MedianAbsoluteDeviation::count)
        .def_prop_ro("absolute", &sad::models::MedianAbsoluteDeviation::absolute)
        .def_prop_ro("b", &sad::models::MedianAbsoluteDeviation::b);

    // =========================================================================
    // CppStreamKMPlusPlus (heavy single-point & batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::StreamKMPlusPlus>(m, "CppStreamKMPlusPlus")
        .def(
            nb::init<std::size_t, std::size_t, std::size_t, std::size_t, std::uint64_t, std::size_t>(),
            "num_clusters"_a = 5,
            "coreset_size"_a = 200,
            "num_iterations"_a = 10,
            "n_max"_a = 1000000,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::StreamKMPlusPlus& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::StreamKMPlusPlus& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::StreamKMPlusPlus& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_partial_with_replay",
            [](sad::models::StreamKMPlusPlus& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_score_partial_with_replay",
            [](sad::models::StreamKMPlusPlus& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_batch",
            [](sad::models::StreamKMPlusPlus& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n, d);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::StreamKMPlusPlus& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::StreamKMPlusPlus& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::StreamKMPlusPlus>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::StreamKMPlusPlus>, "blob"_a)
        .def_prop_ro("num_clusters", &sad::models::StreamKMPlusPlus::num_clusters)
        .def_prop_ro("coreset_size", &sad::models::StreamKMPlusPlus::coreset_size)
        .def_prop_ro("num_iterations", &sad::models::StreamKMPlusPlus::num_iterations)
        .def_prop_ro("n_max", &sad::models::StreamKMPlusPlus::n_max)
        .def_prop_ro("max_levels", &sad::models::StreamKMPlusPlus::max_levels)
        .def_prop_ro("seed", &sad::models::StreamKMPlusPlus::seed)
        .def_prop_ro("dim", &sad::models::StreamKMPlusPlus::dim)
        .def_prop_ro("num_buffered", &sad::models::StreamKMPlusPlus::num_buffered)
        .def_prop_ro("num_centers", &sad::models::StreamKMPlusPlus::num_centers)
        .def_prop_ro("centers", [](const sad::models::StreamKMPlusPlus& self) -> Numpy2DF64 {
            const auto sp = self.centers();
            const std::size_t rows = self.num_centers();
            const std::size_t cols = self.dim();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            }
            return make_numpy_2d(std::move(out), rows, cols);
        });

    // =========================================================================
    // CppKNNCAD (heavy single-point & batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::KNNCAD>(m, "CppKNNCAD")
        .def(
            nb::init<int, std::size_t>(),
            "probationary_period"_a = 150,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::KNNCAD& self, double x) {
                nb::gil_scoped_release release;
                self.fit_partial(x);
            },
            "x"_a)
        .def(
            "fit_partial",
            [](sad::models::KNNCAD& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::KNNCAD& self, double x) -> double {
                nb::gil_scoped_release release;
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::KNNCAD& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::KNNCAD& self, double x) -> double {
                nb::gil_scoped_release release;
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::KNNCAD& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::KNNCAD& self, const Arr1DConstF64& X) {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n);
            },
            "X"_a)
        .def(
            "fit_batch",
            [](sad::models::KNNCAD& self, const Arr2DConstF64& X) {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "KNNCAD is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::KNNCAD& self, const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::KNNCAD& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "KNNCAD is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::KNNCAD& self, const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::KNNCAD& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "KNNCAD is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::KNNCAD>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::KNNCAD>, "blob"_a)
        .def_prop_ro("probationary_period", &sad::models::KNNCAD::probationary_period)
        .def_prop_ro("record_count", &sad::models::KNNCAD::record_count)
        .def_prop_ro("pred", &sad::models::KNNCAD::pred)
        .def_prop_ro("to_init", &sad::models::KNNCAD::to_init)
        .def_prop_ro("training_size", &sad::models::KNNCAD::training_size)
        .def_prop_ro("calibration_size", &sad::models::KNNCAD::calibration_size)
        .def_prop_ro("scores_size", &sad::models::KNNCAD::scores_size)
        .def_prop_ro(
            "sigma",
            [](const sad::models::KNNCAD& self) -> Numpy2DF64 {
                const auto sp = self.sigma();
                auto out = std::make_unique<double[]>(sp.size());
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
                return make_numpy_2d(
                    std::move(out), sad::models::KNNCAD::kDim, sad::models::KNNCAD::kDim);
            },
            nb::rv_policy::move);

    // =========================================================================
    // CppStandardAbsoluteDeviation (sub-2us single-point: GIL held; batch: GIL released)
    // =========================================================================
    nb::enum_<sad::models::SubtractedStat>(m, "SubtractedStat")
        .value("Mean", sad::models::SubtractedStat::Mean)
        .value("Median", sad::models::SubtractedStat::Median);

    nb::class_<sad::models::StandardAbsoluteDeviation>(m, "CppStandardAbsoluteDeviation")
        .def(
            "__init__",
            [](sad::models::StandardAbsoluteDeviation* self,
               const nb::object& subtracted_statistic,
               bool absolute,
               std::size_t window_size,
               std::size_t max_bytes) {
                const auto stat = parse_subtracted_stat_obj(subtracted_statistic);
                new (self) sad::models::StandardAbsoluteDeviation(stat, absolute, window_size, max_bytes);
            },
            "subtracted_statistic"_a = nb::str("mean"),
            "absolute"_a = true,
            "window_size"_a = 500,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::StandardAbsoluteDeviation& self, double x) { self.fit_partial(x); },
            "x"_a)
        .def(
            "fit_partial",
            [](sad::models::StandardAbsoluteDeviation& self, const Arr1DConstF64& x) {
                self.fit_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::StandardAbsoluteDeviation& self, double x) -> double {
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::StandardAbsoluteDeviation& self, const Arr1DConstF64& x) -> double {
                return self.score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::StandardAbsoluteDeviation& self, double x) -> double {
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::StandardAbsoluteDeviation& self, const Arr1DConstF64& x) -> double {
                return self.fit_score_partial(view_1d_f64(x));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::StandardAbsoluteDeviation& self, const Arr1DConstF64& X) {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n);
            },
            "X"_a)
        .def(
            "fit_batch",
            [](sad::models::StandardAbsoluteDeviation& self, const Arr2DConstF64& X) {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "StandardAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::StandardAbsoluteDeviation& self,
               const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::StandardAbsoluteDeviation& self,
               const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "StandardAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::StandardAbsoluteDeviation& self,
               const Arr1DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::StandardAbsoluteDeviation& self,
               const Arr2DConstF64& X) -> Numpy1DF64 {
                if (X.shape(1) != 1) {
                    throw sad::SadException(
                        sad::SadError::DimensionMismatch,
                        "StandardAbsoluteDeviation is univariate: expected 1 column");
                }
                const std::size_t n = X.shape(0);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::StandardAbsoluteDeviation>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::StandardAbsoluteDeviation>, "blob"_a)
        .def_prop_ro("subtracted_statistic", &sad::models::StandardAbsoluteDeviation::subtracted_statistic)
        .def_prop_ro("absolute", &sad::models::StandardAbsoluteDeviation::absolute)
        .def_prop_ro("window_size", &sad::models::StandardAbsoluteDeviation::window_size)
        .def_prop_ro("count", &sad::models::StandardAbsoluteDeviation::count)
        .def_prop_ro("mean", &sad::models::StandardAbsoluteDeviation::mean)
        .def_prop_ro("m2", &sad::models::StandardAbsoluteDeviation::m2)
        .def_prop_ro("win_count", &sad::models::StandardAbsoluteDeviation::win_count);

    // =========================================================================
    // CppxStream (heavy single-point & batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::xStream>(m, "CppxStream")
        .def(
            nb::init<std::size_t, std::size_t, std::size_t, std::size_t, std::uint64_t, std::size_t>(),
            "num_components"_a = 100,
            "n_chains"_a = 100,
            "depth"_a = 15,
            "window_size"_a = 256,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::xStream& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::xStream& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::xStream& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "score_explain_partial",
            [](const sad::models::xStream& self,
               const Arr1DConstF64& x) -> std::tuple<double, Numpy1DF64> {
                const auto sp = view_1d_f64(x);
                const std::size_t k = self.num_components();
                auto out = std::make_unique<double[]>(k);
                double score = 0.0;
                {
                    nb::gil_scoped_release release;
                    score = self.score_explain_partial(sp, std::span<double>(out.get(), k));
                }
                return std::make_tuple(score, make_numpy_1d(std::move(out), k));
            },
            "x"_a)
        .def(
            "project_partial",
            [](const sad::models::xStream& self, const Arr1DConstF64& x) -> Numpy1DF64 {
                const auto sp = view_1d_f64(x);
                const std::size_t k = self.num_components();
                auto out = std::make_unique<double[]>(k);
                {
                    nb::gil_scoped_release release;
                    self.project_partial(sp, std::span<double>(out.get(), k));
                }
                return make_numpy_1d(std::move(out), k);
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::xStream& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n, d);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::xStream& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    sad::ThreadPool* pool = (n >= 16) ? &global_thread_pool() : nullptr;
                    self.score_batch(xp, n, d, out.get(), pool);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::xStream& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "init_with_replay",
            [](sad::models::xStream& self, sad::ReplayRng& rng) {
                self.init_with_rng(rng);
            },
            "rng"_a)
        .def(
            "set_chains_for_replay",
            [](sad::models::xStream& self,
               const Arr2DConstU32& fs,
               const Arr2DConstF64& rand_arr) {
                const std::size_t n_fs = fs.shape(0) * fs.shape(1);
                const std::size_t n_ra = rand_arr.shape(0) * rand_arr.shape(1);
                self.set_chains_for_replay(
                    std::span<const std::uint32_t>(fs.data(), n_fs),
                    std::span<const double>(rand_arr.data(), n_ra));
            },
            "fs"_a,
            "rand_arr"_a)
        .def(
            "set_chains_for_replay",
            [](sad::models::xStream& self,
               const Arr1DConstU32& fs,
               const Arr1DConstF64& rand_arr) {
                self.set_chains_for_replay(
                    std::span<const std::uint32_t>(fs.data(), fs.shape(0)),
                    std::span<const double>(rand_arr.data(), rand_arr.shape(0)));
            },
            "fs"_a,
            "rand_arr"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::xStream>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::xStream>, "blob"_a)
        .def_prop_ro("num_components", &sad::models::xStream::num_components)
        .def_prop_ro("n_chains", &sad::models::xStream::n_chains)
        .def_prop_ro("depth", &sad::models::xStream::depth)
        .def_prop_ro("window_size", &sad::models::xStream::window_size)
        .def_prop_ro("step", &sad::models::xStream::step)
        .def_prop_ro("is_first_window", &sad::models::xStream::is_first_window)
        .def_prop_ro("fs", [](const sad::models::xStream& self) -> Numpy2DU32 {
            const auto sp = self.fs();
            auto out = std::make_unique<std::uint32_t[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint32_t));
            }
            return make_numpy_2d(std::move(out), self.n_chains(), self.depth());
        })
        .def_prop_ro("rand_arr", [](const sad::models::xStream& self) -> Numpy2DF64 {
            const auto sp = self.rand_arr();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            }
            return make_numpy_2d(std::move(out), self.n_chains(), self.num_components());
        })
        .def_prop_ro("deltamax", [](const sad::models::xStream& self) -> Numpy1DF64 {
            const auto sp = self.deltamax();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) {
                std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            }
            return make_numpy_1d(std::move(out), sp.size());
        });

    // =========================================================================
    // CppRSHash (heavy single-point & batch: GIL released)
    // =========================================================================
    nb::class_<sad::models::RSHash>(m, "CppRSHash")
        .def(
            "__init__",
            [](sad::models::RSHash* self,
               const Arr1DConstF64& feature_mins,
               const Arr1DConstF64& feature_maxes,
               double decay,
               std::size_t num_components,
               std::size_t num_hash_fns,
               std::size_t hash_range,
               std::uint64_t seed,
               std::size_t max_bytes) {
                new (self) sad::models::RSHash(
                    view_1d_f64(feature_mins),
                    view_1d_f64(feature_maxes),
                    decay,
                    num_components,
                    num_hash_fns,
                    hash_range,
                    seed,
                    max_bytes);
            },
            "feature_mins"_a,
            "feature_maxes"_a,
            "decay"_a = 0.015,
            "num_components"_a = 100,
            "num_hash_fns"_a = 1,
            "hash_range"_a = 10000,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::RSHash& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::RSHash& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::RSHash& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::RSHash& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n, d);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::RSHash& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    sad::ThreadPool* pool = (n >= 16) ? &global_thread_pool() : nullptr;
                    self.score_batch(xp, n, d, out.get(), pool);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::RSHash& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "init_with_replay",
            [](sad::models::RSHash& self, sad::ReplayRng& rng) {
                self.init_with_rng(rng);
            },
            "rng"_a)
        .def(
            "set_params_for_replay",
            [](sad::models::RSHash& self,
               const Arr1DConstF64& f,
               const Arr1DConstU32& V_flat,
               const Arr1DConstU32& comp_offsets,
               const Arr1DConstF64& alpha_flat,
               const Arr1DConstU64& hash_a,
               const Arr1DConstU64& hash_b) {
                self.set_params_for_replay(
                    view_1d_f64(f),
                    std::span<const std::uint32_t>(V_flat.data(), V_flat.shape(0)),
                    std::span<const std::uint32_t>(comp_offsets.data(), comp_offsets.shape(0)),
                    view_1d_f64(alpha_flat),
                    std::span<const std::uint64_t>(hash_a.data(), hash_a.shape(0)),
                    std::span<const std::uint64_t>(hash_b.data(), hash_b.shape(0)));
            },
            "f"_a,
            "V_flat"_a,
            "comp_offsets"_a,
            "alpha_flat"_a,
            "hash_a"_a,
            "hash_b"_a)
        .def(
            "fit_slots",
            [](sad::models::RSHash& self, const Arr1DConstU64& slots) {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0));
                nb::gil_scoped_release release;
                self.fit_slots(vec);
            },
            "slots"_a)
        .def(
            "fit_slots",
            [](sad::models::RSHash& self, const Arr2DConstU64& slots) {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0) * slots.shape(1));
                nb::gil_scoped_release release;
                self.fit_slots(vec);
            },
            "slots"_a)
        .def(
            "score_slots",
            [](const sad::models::RSHash& self, const Arr1DConstU64& slots) -> double {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0));
                nb::gil_scoped_release release;
                return self.score_slots(vec);
            },
            "slots"_a)
        .def(
            "score_slots",
            [](const sad::models::RSHash& self, const Arr2DConstU64& slots) -> double {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0) * slots.shape(1));
                nb::gil_scoped_release release;
                return self.score_slots(vec);
            },
            "slots"_a)
        .def(
            "fit_score_slots",
            [](sad::models::RSHash& self, const Arr1DConstU64& slots) -> double {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0));
                nb::gil_scoped_release release;
                return self.fit_score_slots(vec);
            },
            "slots"_a)
        .def(
            "fit_score_slots",
            [](sad::models::RSHash& self, const Arr2DConstU64& slots) -> double {
                const auto vec = u64_ptr_to_size_vec(slots.data(), slots.shape(0) * slots.shape(1));
                nb::gil_scoped_release release;
                return self.fit_score_slots(vec);
            },
            "slots"_a)
        .def(
            "hash_component_cell",
            [](const sad::models::RSHash& self,
               std::size_t comp_idx,
               const Arr1DConstF64& x) -> std::uint64_t {
                return self.hash_component_cell(comp_idx, view_1d_f64(x));
            },
            "comp_idx"_a,
            "x"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::RSHash>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::RSHash>, "blob"_a)
        .def_prop_ro("decay", &sad::models::RSHash::decay)
        .def_prop_ro("effS", &sad::models::RSHash::effS)
        .def_prop_ro("num_components", &sad::models::RSHash::num_components)
        .def_prop_ro("num_hash_fns", &sad::models::RSHash::num_hash_fns)
        .def_prop_ro("hash_range", &sad::models::RSHash::hash_range)
        .def_prop_ro("num_dimensions", &sad::models::RSHash::num_dimensions)
        .def_prop_ro("index", &sad::models::RSHash::index)
        .def_prop_ro("f", [](const sad::models::RSHash& self) -> Numpy1DF64 {
            const auto sp = self.f();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            return make_numpy_1d(std::move(out), sp.size());
        })
        .def_prop_ro("V_flat", [](const sad::models::RSHash& self) -> Numpy1DU32 {
            const auto sp = self.V_flat();
            auto out = std::make_unique<std::uint32_t[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint32_t));
            return make_numpy_1d(std::move(out), sp.size());
        })
        .def_prop_ro("comp_offsets", [](const sad::models::RSHash& self) -> Numpy1DU32 {
            const auto sp = self.comp_offsets();
            auto out = std::make_unique<std::uint32_t[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint32_t));
            return make_numpy_1d(std::move(out), sp.size());
        })
        .def_prop_ro("alpha_flat", [](const sad::models::RSHash& self) -> Numpy1DF64 {
            const auto sp = self.alpha_flat();
            auto out = std::make_unique<double[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(double));
            return make_numpy_1d(std::move(out), sp.size());
        })
        .def_prop_ro("hash_a", [](const sad::models::RSHash& self) -> Numpy1DU64 {
            const auto sp = self.hash_a();
            auto out = std::make_unique<std::uint64_t[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint64_t));
            return make_numpy_1d(std::move(out), sp.size());
        })
        .def_prop_ro("hash_b", [](const sad::models::RSHash& self) -> Numpy1DU64 {
            const auto sp = self.hash_b();
            auto out = std::make_unique<std::uint64_t[]>(sp.size());
            if (!sp.empty()) std::memcpy(out.get(), sp.data(), sp.size() * sizeof(std::uint64_t));
            return make_numpy_1d(std::move(out), sp.size());
        });

    // =========================================================================
    // CppOnlineIsolationForest (heavy single-point & batch: GIL released)
    // =========================================================================
    nb::enum_<sad::models::GrowthCriterion>(m, "GrowthCriterion")
        .value("Adaptive", sad::models::GrowthCriterion::Adaptive)
        .value("Fixed", sad::models::GrowthCriterion::Fixed);

    nb::class_<sad::models::OnlineIsolationForest>(m, "CppOnlineIsolationForest")
        .def(
            "__init__",
            [](sad::models::OnlineIsolationForest* self,
               std::size_t num_trees,
               std::size_t max_leaf_samples,
               std::size_t window_size,
               const nb::object& growth_criterion,
               double subsample,
               std::size_t branching_factor,
               std::uint64_t seed,
               std::size_t max_bytes) {
                const auto gc = parse_growth_criterion_obj(growth_criterion);
                new (self) sad::models::OnlineIsolationForest(
                    num_trees,
                    max_leaf_samples,
                    window_size,
                    gc,
                    subsample,
                    branching_factor,
                    seed,
                    max_bytes);
            },
            "num_trees"_a = 100,
            "max_leaf_samples"_a = 32,
            "window_size"_a = 2048,
            "growth_criterion"_a = nb::str("adaptive"),
            "subsample"_a = 1.0,
            "branching_factor"_a = 2,
            "seed"_a = 0,
            "max_bytes"_a = sad::kDefaultMaxBytes)
        .def(
            "fit_partial",
            [](sad::models::OnlineIsolationForest& self, const Arr1DConstF64& x) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial(sp);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::OnlineIsolationForest& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.score_partial(sp);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::OnlineIsolationForest& self, const Arr1DConstF64& x) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial(sp);
            },
            "x"_a)
        .def(
            "explain_partial",
            [](const sad::models::OnlineIsolationForest& self,
               const Arr1DConstF64& x) -> Numpy1DF64 {
                const auto sp = view_1d_f64(x);
                const std::size_t d = sp.size();
                auto out = std::make_unique<double[]>(d);
                {
                    nb::gil_scoped_release release;
                    self.explain_partial(sp, std::span<double>(out.get(), d));
                }
                return make_numpy_1d(std::move(out), d);
            },
            "x"_a)
        .def(
            "fit_partial_with_replay",
            [](sad::models::OnlineIsolationForest& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                self.fit_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_score_partial_with_replay",
            [](sad::models::OnlineIsolationForest& self,
               const Arr1DConstF64& x,
               sad::ReplayRng& rng) -> double {
                const auto sp = view_1d_f64(x);
                nb::gil_scoped_release release;
                return self.fit_score_partial_with_rng(sp, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_batch",
            [](sad::models::OnlineIsolationForest& self, const Arr2DConstF64& X) {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                nb::gil_scoped_release release;
                self.fit_batch(xp, n, d);
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::OnlineIsolationForest& self,
               const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    sad::ThreadPool* pool = (n >= 16) ? &global_thread_pool() : nullptr;
                    self.score_batch(xp, n, d, out.get(), pool);
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::OnlineIsolationForest& self, const Arr2DConstF64& X) -> Numpy1DF64 {
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                const double* xp = X.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(xp, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::OnlineIsolationForest>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::OnlineIsolationForest>, "blob"_a)
        .def_prop_ro("num_trees", &sad::models::OnlineIsolationForest::num_trees)
        .def_prop_ro("max_leaf_samples", &sad::models::OnlineIsolationForest::max_leaf_samples)
        .def_prop_ro("window_size", &sad::models::OnlineIsolationForest::window_size)
        .def_prop_ro("growth_criterion", &sad::models::OnlineIsolationForest::growth_criterion)
        .def_prop_ro("subsample", &sad::models::OnlineIsolationForest::subsample)
        .def_prop_ro("branching_factor", &sad::models::OnlineIsolationForest::branching_factor)
        .def_prop_ro("num_dimensions", &sad::models::OnlineIsolationForest::num_dimensions)
        .def_prop_ro("current_window_len", &sad::models::OnlineIsolationForest::current_window_len)
        .def_prop_ro("normalization", &sad::models::OnlineIsolationForest::normalization)
        .def_prop_ro("live_node_count", &sad::models::OnlineIsolationForest::live_node_count);

    // =========================================================================
    // CppConformalProbabilityCalibrator (sub-2us single-point: GIL held; batch: GIL released)
    // =========================================================================
    nb::class_<sad::transforms::ConformalProbabilityCalibrator>(
        m, "CppConformalProbabilityCalibrator")
        .def(nb::init<std::size_t>(), "window_size"_a = 300)
        .def("fit_partial", &sad::transforms::ConformalProbabilityCalibrator::fit_partial, "score"_a)
        .def(
            "transform_partial",
            &sad::transforms::ConformalProbabilityCalibrator::transform_partial,
            "score"_a)
        .def(
            "fit_transform_partial",
            &sad::transforms::ConformalProbabilityCalibrator::fit_transform_partial,
            "score"_a)
        .def(
            "fit_batch",
            [](sad::transforms::ConformalProbabilityCalibrator& self, const Arr1DConstF64& scores) {
                const std::size_t n = scores.shape(0);
                const double* sp = scores.data();
                nb::gil_scoped_release release;
                self.fit_batch(sp, n);
            },
            "scores"_a)
        .def(
            "transform_batch",
            [](const sad::transforms::ConformalProbabilityCalibrator& self,
               const Arr1DConstF64& scores) -> Numpy1DF64 {
                const std::size_t n = scores.shape(0);
                const double* sp = scores.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.transform_batch(sp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "scores"_a)
        .def(
            "fit_transform_batch",
            [](sad::transforms::ConformalProbabilityCalibrator& self,
               const Arr1DConstF64& scores) -> Numpy1DF64 {
                const std::size_t n = scores.shape(0);
                const double* sp = scores.data();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_transform_batch(sp, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "scores"_a)
        .def("reset", &sad::transforms::ConformalProbabilityCalibrator::reset)
        .def("save_snapshot", &bind_save_snapshot<sad::transforms::ConformalProbabilityCalibrator>)
        .def(
            "load_snapshot",
            &bind_load_snapshot<sad::transforms::ConformalProbabilityCalibrator>,
            "blob"_a)
        .def_prop_ro("window_size", &sad::transforms::ConformalProbabilityCalibrator::window_size)
        .def_prop_ro("window_len", &sad::transforms::ConformalProbabilityCalibrator::window_len)
        .def_prop_ro("sorted_count", &sad::transforms::ConformalProbabilityCalibrator::sorted_count)
        .def_prop_ro(
            "sorted_capacity",
            &sad::transforms::ConformalProbabilityCalibrator::sorted_capacity);

    // =========================================================================
    // CppDrainLogParser (single-line: GIL held; batch: GIL released)
    // =========================================================================
    nb::class_<sad::transforms::DrainLogParser>(m, "CppDrainLogParser")
        .def(
            nb::init<int, double, std::size_t, std::size_t, std::size_t, std::size_t>(),
            "depth"_a = 4,
            "st"_a = 0.4,
            "max_child"_a = 100,
            "max_clusters"_a = 100000,
            "max_tokens"_a = 4096,
            "max_token_len"_a = 1024)
        .def(
            "fit_partial",
            [](sad::transforms::DrainLogParser& self, const std::string& line) {
                self.fit_partial(line);
            },
            "line"_a)
        .def(
            "transform_partial",
            [](const sad::transforms::DrainLogParser& self, const std::string& line) -> double {
                return self.transform_partial(line);
            },
            "line"_a)
        .def(
            "fit_transform_partial",
            [](sad::transforms::DrainLogParser& self, const std::string& line) -> double {
                return self.fit_transform_partial(line);
            },
            "line"_a)
        .def(
            "fit_batch",
            [](sad::transforms::DrainLogParser& self, const std::vector<std::string>& lines) {
                nb::gil_scoped_release release;
                self.fit_batch(std::span<const std::string>(lines.data(), lines.size()));
            },
            "lines"_a)
        .def(
            "transform_batch",
            [](const sad::transforms::DrainLogParser& self,
               const std::vector<std::string>& lines) -> Numpy1DF64 {
                const std::size_t n = lines.size();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.transform_batch(
                        std::span<const std::string>(lines.data(), n),
                        std::span<double>(out.get(), n));
                }
                return make_numpy_1d(std::move(out), n);
            },
            "lines"_a)
        .def(
            "fit_transform_batch",
            [](sad::transforms::DrainLogParser& self,
               const std::vector<std::string>& lines) -> Numpy1DF64 {
                const std::size_t n = lines.size();
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_transform_batch(
                        std::span<const std::string>(lines.data(), n),
                        std::span<double>(out.get(), n));
                }
                return make_numpy_1d(std::move(out), n);
            },
            "lines"_a)
        .def("reset", &sad::transforms::DrainLogParser::reset)
        .def(
            "template_for_event",
            &sad::transforms::DrainLogParser::template_for_event,
            "event_id"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::transforms::DrainLogParser>)
        .def("load_snapshot", &bind_load_snapshot<sad::transforms::DrainLogParser>, "blob"_a)
        .def_prop_ro("depth", &sad::transforms::DrainLogParser::depth)
        .def_prop_ro("st", &sad::transforms::DrainLogParser::st)
        .def_prop_ro("max_child", &sad::transforms::DrainLogParser::max_child)
        .def_prop_ro("max_clusters", &sad::transforms::DrainLogParser::max_clusters)
        .def_prop_ro("max_tokens", &sad::transforms::DrainLogParser::max_tokens)
        .def_prop_ro("max_token_len", &sad::transforms::DrainLogParser::max_token_len)
        .def_prop_ro("cluster_count", &sad::transforms::DrainLogParser::cluster_count)
        .def_prop_ro("node_count", &sad::transforms::DrainLogParser::node_count)
        .def_prop_ro("next_event_id", &sad::transforms::DrainLogParser::next_event_id);

    // =========================================================================
    // CppDAMP (deterministic backward-doubling discord search; GIL released)
    // =========================================================================
    nb::class_<sad::models::DAMP>(m, "CppDAMP")
        .def(
            nb::init<std::size_t, std::size_t, std::optional<std::size_t>>(),
            "window_length"_a,
            "history_size"_a = 10000,
            "probationary_period"_a = std::nullopt)
        .def(
            "fit_partial",
            [](sad::models::DAMP& self, double x) {
                nb::gil_scoped_release release;
                self.fit_partial(x);
            },
            "x"_a)
        .def(
            "score_partial",
            [](const sad::models::DAMP& self, double x) {
                nb::gil_scoped_release release;
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::DAMP& self, double x) {
                nb::gil_scoped_release release;
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::DAMP& self, Arr1DConstF64 X) {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(ptr[i]);
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::DAMP& self, Arr1DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::DAMP& self, Arr1DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::DAMP>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::DAMP>, "blob"_a)
        .def_prop_ro("window_length", &sad::models::DAMP::window_length)
        .def_prop_ro("history_size", &sad::models::DAMP::history_size)
        .def_prop_ro("probationary_period", &sad::models::DAMP::probationary_period);

    // =========================================================================
    // CppSAND (FFT SBD + k-Shape clustering; GIL released)
    // =========================================================================
    nb::class_<sad::models::SAND>(m, "CppSAND")
        .def(
            nb::init<
                std::size_t,
                std::optional<std::size_t>,
                std::size_t,
                std::size_t,
                double,
                std::optional<double>,
                std::uint64_t>(),
            "subsequence_length"_a,
            "centroid_length"_a = std::nullopt,
            "num_clusters"_a = 6,
            "batch_size"_a = 5000,
            "alpha"_a = 0.5,
            "min_weight"_a = std::nullopt,
            "seed"_a = 0)
        .def(
            "fit_partial",
            [](sad::models::SAND& self, double x) {
                nb::gil_scoped_release release;
                self.fit_partial(x);
            },
            "x"_a)
        .def(
            "fit_partial_with_replay",
            [](sad::models::SAND& self, double x, sad::ReplayRng& rng) {
                nb::gil_scoped_release release;
                self.fit_partial_with_rng(x, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "score_partial",
            [](const sad::models::SAND& self, double x) {
                nb::gil_scoped_release release;
                return self.score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::SAND& self, double x) {
                nb::gil_scoped_release release;
                return self.fit_score_partial(x);
            },
            "x"_a)
        .def(
            "fit_score_partial_with_replay",
            [](sad::models::SAND& self, double x, sad::ReplayRng& rng) {
                nb::gil_scoped_release release;
                return self.fit_score_partial_with_rng(x, rng);
            },
            "x"_a,
            "rng"_a)
        .def(
            "fit_batch",
            [](sad::models::SAND& self, Arr1DConstF64 X) {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    self.fit_partial(ptr[i]);
                }
            },
            "X"_a)
        .def(
            "score_batch",
            [](const sad::models::SAND& self, Arr1DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::SAND& self, Arr1DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::SAND>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::SAND>, "blob"_a)
        .def_prop_ro("subsequence_length", &sad::models::SAND::subsequence_length)
        .def_prop_ro("centroid_length", &sad::models::SAND::centroid_length)
        .def_prop_ro("num_clusters", &sad::models::SAND::num_clusters)
        .def_prop_ro("batch_size", &sad::models::SAND::batch_size);

    // =========================================================================
    // CppEXPoSE (RFF kernel mean embedding; GIL released)
    // =========================================================================
    nb::class_<sad::models::EXPoSE>(m, "CppEXPoSE")
        .def(
            nb::init<std::size_t, double, std::optional<double>, std::uint64_t>(),
            "num_random_features"_a = 2000,
            "gamma"_a = 1.0,
            "decay"_a = std::nullopt,
            "seed"_a = 0)
        .def(
            "set_frequencies_for_replay",
            [](sad::models::EXPoSE& self, Arr2DConstF64 freq) {
                self.set_frequencies_for_replay(freq.data(), freq.shape(0), freq.shape(1));
            },
            "frequencies"_a)
        .def(
            "fit_partial",
            [](sad::models::EXPoSE& self, Arr1DConstF64 x) {
                const double* ptr = x.data();
                const std::size_t d = x.shape(0);
                nb::gil_scoped_release release;
                self.fit_partial(std::span<const double>(ptr, d));
            },
            "x"_a)
        .def(
            "score_partial",
            [](sad::models::EXPoSE& self, Arr1DConstF64 x) {
                const double* ptr = x.data();
                const std::size_t d = x.shape(0);
                nb::gil_scoped_release release;
                return self.score_partial(std::span<const double>(ptr, d));
            },
            "x"_a)
        .def(
            "fit_score_partial",
            [](sad::models::EXPoSE& self, Arr1DConstF64 x) {
                const double* ptr = x.data();
                const std::size_t d = x.shape(0);
                nb::gil_scoped_release release;
                return self.fit_score_partial(std::span<const double>(ptr, d));
            },
            "x"_a)
        .def(
            "fit_batch",
            [](sad::models::EXPoSE& self, Arr2DConstF64 X) {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                nb::gil_scoped_release release;
                self.fit_batch(ptr, n, d);
            },
            "X"_a)
        .def(
            "score_batch",
            [](sad::models::EXPoSE& self, Arr2DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.score_batch(ptr, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def(
            "fit_score_batch",
            [](sad::models::EXPoSE& self, Arr2DConstF64 X) -> Numpy1DF64 {
                const double* ptr = X.data();
                const std::size_t n = X.shape(0);
                const std::size_t d = X.shape(1);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_score_batch(ptr, n, d, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "X"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::models::EXPoSE>)
        .def("load_snapshot", &bind_load_snapshot<sad::models::EXPoSE>, "blob"_a)
        .def_prop_ro("num_random_features", &sad::models::EXPoSE::num_random_features)
        .def_prop_ro("gamma", &sad::models::EXPoSE::gamma);

    // =========================================================================
    // CppOneShotSTL (deterministic online seasonal-trend decomposition)
    // =========================================================================
    nb::class_<sad::transforms::OneShotSTL>(m, "CppOneShotSTL")
        .def(
            nb::init<std::size_t, double, std::size_t, std::size_t, std::size_t, double>(),
            "period"_a,
            "lam"_a = 1.0,
            "num_init_periods"_a = 4,
            "num_iterations"_a = 8,
            "shift_window"_a = 0,
            "shift_threshold"_a = 5.0)
        .def(
            "fit_partial",
            [](sad::transforms::OneShotSTL& self, double y) {
                nb::gil_scoped_release release;
                self.fit_partial(y);
            },
            "y"_a)
        .def(
            "transform_partial",
            [](const sad::transforms::OneShotSTL& self, double y) {
                nb::gil_scoped_release release;
                return self.transform_partial(y);
            },
            "y"_a)
        .def(
            "fit_transform_partial",
            [](sad::transforms::OneShotSTL& self, double y) {
                nb::gil_scoped_release release;
                return self.fit_transform_partial(y);
            },
            "y"_a)
        .def(
            "fit_batch",
            [](sad::transforms::OneShotSTL& self, Arr1DConstF64 y) {
                const double* ptr = y.data();
                const std::size_t n = y.shape(0);
                nb::gil_scoped_release release;
                self.fit_batch(ptr, n);
            },
            "y"_a)
        .def(
            "transform_batch",
            [](const sad::transforms::OneShotSTL& self, Arr1DConstF64 y) -> Numpy1DF64 {
                const double* ptr = y.data();
                const std::size_t n = y.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.transform_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "y"_a)
        .def(
            "fit_transform_batch",
            [](sad::transforms::OneShotSTL& self, Arr1DConstF64 y) -> Numpy1DF64 {
                const double* ptr = y.data();
                const std::size_t n = y.shape(0);
                auto out = std::make_unique<double[]>(n);
                {
                    nb::gil_scoped_release release;
                    self.fit_transform_batch(ptr, n, out.get());
                }
                return make_numpy_1d(std::move(out), n);
            },
            "y"_a)
        .def("save_snapshot", &bind_save_snapshot<sad::transforms::OneShotSTL>)
        .def("load_snapshot", &bind_load_snapshot<sad::transforms::OneShotSTL>, "blob"_a)
        .def_prop_ro("period", &sad::transforms::OneShotSTL::period)
        .def_prop_ro("lam", &sad::transforms::OneShotSTL::lam)
        .def_prop_ro("num_init_periods", &sad::transforms::OneShotSTL::num_init_periods)
        .def_prop_ro("num_iterations", &sad::transforms::OneShotSTL::num_iterations)
        .def_prop_ro("shift_window", &sad::transforms::OneShotSTL::shift_window)
        .def_prop_ro("shift_threshold", &sad::transforms::OneShotSTL::shift_threshold);

    // =========================================================================
    // Multi-Stream Concurrent Runner (GIL-free across C++ ThreadPool, 15 models)
    // =========================================================================
    m.def(
        "run_multi_stream_fit_score",
        [](const nb::sequence& models_seq, const nb::sequence& arrays_seq) -> nb::list {
            const std::size_t m_count = nb::len(models_seq);
            if (m_count != nb::len(arrays_seq)) {
                throw sad::SadException(
                    sad::SadError::InvalidArgument,
                    "run_multi_stream_fit_score: models and arrays must have equal length");
            }

            using ModelPtr = std::variant<
                sad::models::LODA*,
                sad::models::HalfSpaceTrees*,
                sad::models::RobustRandomCutForest*,
                sad::models::ExactStorm*,
                sad::models::PEWMA*,
                sad::models::MedianAbsoluteDeviation*,
                sad::models::StreamKMPlusPlus*,
                sad::models::KNNCAD*,
                sad::models::StandardAbsoluteDeviation*,
                sad::models::xStream*,
                sad::models::RSHash*,
                sad::models::OnlineIsolationForest*,
                sad::models::DAMP*,
                sad::models::SAND*,
                sad::models::EXPoSE*>;

            struct StreamTask {
                ModelPtr model;
                const double* data = nullptr;
                std::size_t n = 0;
                std::size_t d = 0;
                std::unique_ptr<double[]> out;
            };

            std::vector<StreamTask> tasks;
            tasks.reserve(m_count);
            std::vector<nb::object> keepalive;
            keepalive.reserve(m_count * 2);

            for (std::size_t i = 0; i < m_count; ++i) {
                nb::object m_obj = nb::borrow<nb::object>(models_seq[i]);
                if (nb::hasattr(m_obj, "_cpp")) {
                    nb::object inner = nb::getattr(m_obj, "_cpp");
                    if (!inner.is_none()) {
                        m_obj = inner;
                    }
                }
                keepalive.push_back(m_obj);

                ModelPtr ptr;
                bool is_univariate = false;
                if (nb::isinstance<sad::models::LODA>(m_obj)) {
                    ptr = nb::cast<sad::models::LODA*>(m_obj);
                } else if (nb::isinstance<sad::models::HalfSpaceTrees>(m_obj)) {
                    ptr = nb::cast<sad::models::HalfSpaceTrees*>(m_obj);
                } else if (nb::isinstance<sad::models::RobustRandomCutForest>(m_obj)) {
                    ptr = nb::cast<sad::models::RobustRandomCutForest*>(m_obj);
                } else if (nb::isinstance<sad::models::ExactStorm>(m_obj)) {
                    ptr = nb::cast<sad::models::ExactStorm*>(m_obj);
                } else if (nb::isinstance<sad::models::PEWMA>(m_obj)) {
                    ptr = nb::cast<sad::models::PEWMA*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::MedianAbsoluteDeviation>(m_obj)) {
                    ptr = nb::cast<sad::models::MedianAbsoluteDeviation*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::StreamKMPlusPlus>(m_obj)) {
                    ptr = nb::cast<sad::models::StreamKMPlusPlus*>(m_obj);
                } else if (nb::isinstance<sad::models::KNNCAD>(m_obj)) {
                    ptr = nb::cast<sad::models::KNNCAD*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::StandardAbsoluteDeviation>(m_obj)) {
                    ptr = nb::cast<sad::models::StandardAbsoluteDeviation*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::xStream>(m_obj)) {
                    ptr = nb::cast<sad::models::xStream*>(m_obj);
                } else if (nb::isinstance<sad::models::RSHash>(m_obj)) {
                    ptr = nb::cast<sad::models::RSHash*>(m_obj);
                } else if (nb::isinstance<sad::models::OnlineIsolationForest>(m_obj)) {
                    ptr = nb::cast<sad::models::OnlineIsolationForest*>(m_obj);
                } else if (nb::isinstance<sad::models::DAMP>(m_obj)) {
                    ptr = nb::cast<sad::models::DAMP*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::SAND>(m_obj)) {
                    ptr = nb::cast<sad::models::SAND*>(m_obj);
                    is_univariate = true;
                } else if (nb::isinstance<sad::models::EXPoSE>(m_obj)) {
                    ptr = nb::cast<sad::models::EXPoSE*>(m_obj);
                } else {
                    throw sad::SadException(
                        sad::SadError::InvalidArgument,
                        "run_multi_stream_fit_score: unsupported model type at index " +
                            std::to_string(i));
                }

                nb::object a_obj = nb::borrow<nb::object>(arrays_seq[i]);
                keepalive.push_back(a_obj);

                StreamTask task{};
                task.model = ptr;

                if (is_univariate) {
                    Arr1DConstF64 a1;
                    Arr2DConstF64 a2;
                    if (nb::try_cast<Arr1DConstF64>(a_obj, a1)) {
                        task.data = a1.data();
                        task.n = a1.shape(0);
                        task.d = 1;
                    } else if (nb::try_cast<Arr2DConstF64>(a_obj, a2)) {
                        if (a2.shape(1) != 1) {
                            throw sad::SadException(
                                sad::SadError::DimensionMismatch,
                                "run_multi_stream_fit_score: univariate model expects 1 column");
                        }
                        task.data = a2.data();
                        task.n = a2.shape(0);
                        task.d = 1;
                    } else {
                        throw sad::SadException(
                            sad::SadError::InvalidArgument,
                            "run_multi_stream_fit_score: expected C-contiguous float64 1D or 2D array at index " +
                                std::to_string(i));
                    }
                } else {
                    Arr2DConstF64 a2;
                    if (!nb::try_cast<Arr2DConstF64>(a_obj, a2)) {
                        throw sad::SadException(
                            sad::SadError::InvalidArgument,
                            "run_multi_stream_fit_score: expected C-contiguous float64 2D array at index " +
                                std::to_string(i));
                    }
                    task.data = a2.data();
                    task.n = a2.shape(0);
                    task.d = a2.shape(1);
                }

                task.out = std::make_unique<double[]>(task.n);
                tasks.push_back(std::move(task));
            }

            {
                nb::gil_scoped_release release;
                sad::run_multi_stream(global_thread_pool(), m_count, [&](std::size_t s) {
                    auto& t = tasks[s];
                    std::visit(
                        [&](auto* model_ptr) {
                            using T = std::decay_t<decltype(*model_ptr)>;
                            if constexpr (std::is_same_v<T, sad::models::PEWMA> ||
                                          std::is_same_v<T, sad::models::MedianAbsoluteDeviation> ||
                                          std::is_same_v<T, sad::models::StandardAbsoluteDeviation> ||
                                          std::is_same_v<T, sad::models::KNNCAD> ||
                                          std::is_same_v<T, sad::models::DAMP> ||
                                          std::is_same_v<T, sad::models::SAND>) {
                                model_ptr->fit_score_batch(t.data, t.n, t.out.get());
                            } else {
                                model_ptr->fit_score_batch(t.data, t.n, t.d, t.out.get());
                            }
                        },
                        t.model);
                });
            }

            nb::list results;
            for (std::size_t i = 0; i < m_count; ++i) {
                results.append(make_numpy_1d(std::move(tasks[i].out), tasks[i].n));
            }
            return results;
        },
        "models"_a,
        "arrays"_a);
}
