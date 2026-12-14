#include <sad/models/damp.hpp>
#include <sad/models/expose.hpp>
#include <sad/models/loda.hpp>
#include <sad/transforms/conformal_calibrator.hpp>
#include <sad/transforms/one_shot_stl.hpp>

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    sad::transforms::OneShotSTL stl(12);
    sad::models::DAMP damp(12, 200);
    sad::transforms::ConformalProbabilityCalibrator cal(50);

    double max_normal_p = 0.0;
    double spike_p = 0.0;
    for (int i = 0; i < 140; ++i) {
        double y = std::sin(2.0 * 3.141592653589793 * i / 12.0) + 0.02 * std::sin(0.7 * i);
        if (i == 130) {
            y += 8.0;
        }
        double res = stl.fit_transform_partial(y);
        double s = damp.fit_score_partial(res);
        double p = cal.fit_transform_partial(s);
        if (i >= 100 && i < 125) {
            max_normal_p = std::max(max_normal_p, p);
        }
        if (i == 130) {
            spike_p = p;
        }
    }
    std::cout << "Standalone C++ consumer OK: spike_p=" << spike_p
              << " max_normal_p=" << max_normal_p << "\n";
    return (spike_p >= 0.9) ? 0 : 1;
}
