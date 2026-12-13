// Exact minimization skyline and hypervolume for the three-objective DTLZ sweep.
// Build with a C++17 compiler. The four contiguous FP32 rows are f1, f2, f3, CV.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using Point = std::array<float, 3>;
using Envelope = std::map<float, float>;

struct Volume {
    std::array<double, 3> ref;
    double left = 0, area = 0, integral = 0;

    void advance(double x) {
        x = std::min(x, ref[0]);
        integral += area * (x - left);
        left = x;
    }

    // Change in union area when a yz rectangle is added or removed.
    double rectangle(double y, double z, double top, Envelope::const_iterator next,
                     const Envelope& skyline) const {
        const double right = next == skyline.end() ? ref[1] : std::min<double>(next->first, ref[1]);
        return (right - std::min(y, ref[1])) * (std::min(top, ref[2]) - std::min(z, ref[2]));
    }
};

int main(int argc, char** argv) try {
    if (argc != 9)
        throw std::invalid_argument("Usage: front fitness.f32 front.f32 rx ry rz wide_x wide_y wide_z");
    Volume boxes[2]{};
    for (int i = 0; i < 6; ++i) boxes[i / 3].ref[i % 3] = std::stod(argv[3 + i]);

    std::ifstream file(argv[1], std::ios::ate | std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % 16) throw std::runtime_error("Invalid snapshot length");
    const auto n = static_cast<size_t>(bytes) / 16;
    std::vector<Point> rows(n);
    file.seekg(0);
    {
        std::vector<float> values(n);
        for (int k = 0; k <= 3; ++k) {
            file.read(reinterpret_cast<char*>(values.data()), n * sizeof(float));
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(values[i])) throw std::runtime_error("Non-finite snapshot");
                if (k < 3) rows[i][k] = values[i];
                else if (values[i] != 0) throw std::runtime_error("Expected unconstrained DTLZ");
            }
        }
    }
    std::sort(rows.begin(), rows.end());
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    size_t distinct = 0, front = 0;
    Envelope skyline;
    for (size_t i = 0; i < n;) {
        const auto& point = rows[i];
        const auto [x, y, z] = point;
        size_t end = i + 1;
        while (end < n && rows[end] == point) ++end;
        const auto copies = end - i;
        i = end;
        // x never decreases. On the yz envelope, z strictly decreases as
        // y increases. A predecessor no higher than z dominates this row.
        auto pos = skyline.upper_bound(y);
        if (pos != skyline.begin() && std::prev(pos)->second <= z) continue;
        front += copies;
        ++distinct;
        out.write(reinterpret_cast<const char*>(point.data()), 3 * sizeof(float));
        for (auto& box : boxes) box.advance(x);
        pos = skyline.lower_bound(y);
        const double top = pos == skyline.begin() ? INFINITY : std::prev(pos)->second;
        while (pos != skyline.end() && pos->second >= z) {
            for (auto& box : boxes)
                box.area -= box.rectangle(pos->first, pos->second, top, std::next(pos), skyline);
            pos = skyline.erase(pos);
        }
        for (auto& box : boxes) box.area += box.rectangle(y, z, top, pos, skyline);
        skyline.emplace_hint(pos, y, z);
    }
    out.close();
    std::cout << n << " " << front << " " << distinct << std::setprecision(17);
    for (auto& box : boxes) {
        box.advance(box.ref[0]);
        std::cout << " " << box.integral;
    }
    std::cout << "\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
