#include "PeleC.H"
#include "IndexDefines.H"

#include <cmath>

void
PeleC::construct_old_thermal_source(amrex::Real time, amrex::Real /*dt*/)
{
  const amrex::MultiFab& S_old = get_old_data(State_Type);

  int ng = 0;

  old_sources[thermal_src]->setVal(0.0);

  if (!add_thermal_src) {
    return;
  }

  fill_thermal_source(time, 0.0, S_old, *old_sources[thermal_src], ng);

  old_sources[thermal_src]->FillBoundary(geom.periodicity());
}

void
PeleC::construct_new_thermal_source(amrex::Real time, amrex::Real /*dt*/)
{
  const amrex::MultiFab& S_old = get_old_data(State_Type);
  const amrex::MultiFab& S_new = get_new_data(State_Type);

  int ng = 0;

  new_sources[thermal_src]->setVal(0.0);

  if (!add_thermal_src) {
    return;
  }

  fill_thermal_source(time, 0.0, S_new, *new_sources[thermal_src], ng);
}

void
PeleC::fill_thermal_source(
  amrex::Real time,
  amrex::Real /*dt*/,
  const amrex::MultiFab& state,
  amrex::MultiFab& thermal_src,
  int ng)
{
  auto const& fact =
    dynamic_cast<amrex::EBFArrayBoxFactory const&>(state.Factory());
  auto const& flags = fact.getMultiEBCellFlagFab();

  const auto geomdata = geom.data();

  // Precompute pulse parameters (scalar arithmetic, done once per evaluation)
  amrex::Real pulse_period = 0.0;
  amrex::Real sigma_t = 0.0;
  amrex::Real spatial_int = 0.0;
  amrex::Real temporal_int = 0.0;
  amrex::Real A0 = 0.0;

  if (add_thermal_src && thermal_frequency > 0.0 && thermal_radius > 0.0) {
    pulse_period = 1.0 / thermal_frequency;
    sigma_t = thermal_pulse_dur / 2.355;

    constexpr amrex::Real pi = 3.14159265358979323846;
#if AMREX_SPACEDIM == 3
    spatial_int = std::pow(2.0 * pi, 1.5) * std::pow(thermal_radius, 3);
#else
    spatial_int = 2.0 * pi * thermal_radius * thermal_radius;
#endif

    temporal_int = sigma_t * std::sqrt(2.0 * pi);

    if (spatial_int * temporal_int > 0.0) {
      A0 = thermal_E_pulse / (spatial_int * temporal_int);
    }
  }

  amrex::Real loc_x = thermal_loc_x;
  amrex::Real loc_y = thermal_loc_y;
  amrex::Real loc_z = thermal_loc_z;
  amrex::Real radius = thermal_radius;
  amrex::Real start_time = thermal_start_time;
  amrex::Real laser_dur = thermal_laser_dur;
  amrex::Real l_pulse_period = pulse_period;
  amrex::Real l_sigma_t = sigma_t;
  amrex::Real l_A0 = A0;

  auto const& flagarrs = flags.const_arrays();
  auto const& srcs = thermal_src.arrays();
  const amrex::IntVect ngs(ng);

  amrex::ParallelFor(
    thermal_src, ngs, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
      if (!flagarrs[nbx](i, j, k).isCovered()) {
        auto& src = srcs[nbx];

        // Time window check
        amrex::Real t = time;
        if (t < start_time || t > start_time + laser_dur) {
          return;
        }

        // Temporal profile
        amrex::Real t_mod = std::fmod(t, l_pulse_period);
        amrex::Real t_center = 0.5 * l_pulse_period;

        // Skip if temporally far from pulse (beyond 4 sigma, contribution < 0.03%)
        if (std::abs(t_mod - t_center) > 4.0 * l_sigma_t) {
          return;
        }

        amrex::Real temporal = std::exp(
          -((t_mod - t_center) * (t_mod - t_center)) /
          (2.0 * l_sigma_t * l_sigma_t));

        // Spatial profile
        const auto prob_lo = geomdata.ProbLo();
        const auto dx = geomdata.CellSize();

        amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
        amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];

        amrex::Real dist_sq = 0.0;
#if AMREX_SPACEDIM == 3
        amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];
        dist_sq = (x - loc_x) * (x - loc_x) +
                  (y - loc_y) * (y - loc_y) +
                  (z - loc_z) * (z - loc_z);
#else
        dist_sq = (x - loc_x) * (x - loc_x) +
                  (y - loc_y) * (y - loc_y);
        amrex::ignore_unused(loc_z);
#endif

        amrex::Real spatial = std::exp(-dist_sq / (2.0 * radius * radius));

        amrex::Real source_val = l_A0 * spatial * temporal;

        src(i, j, k, UEDEN) += source_val;
      }
    });

  amrex::Gpu::synchronize();
}
