! Shallow lake phosphorus management. Each policy chooses an annual discharge
! from observed concentrations. The same policy runs on every inflow sequence.
! Policy.layout in src/dps_policylib/policy.py defines the flat parameter order.

module lake_v2_policylib_mod
  use iso_c_binding
  implicit none

contains

  pure subroutine eval_bspline_cubic(xval, ms, basis)
    real(c_double), intent(in) :: xval
    integer(c_int), intent(in) :: ms
    real(c_double), intent(out) :: basis(ms)
    integer :: nint, m, deg, lastv
    real(c_double) :: x, u, om, knots(32), ncurr(32), nnext(32), d1, d2, t1, t2

    ! Clip concentrations to the spline domain. Six basis functions give
    ! three equal spans with explicit cubic polynomials.
    x = max(0.d0, min(1.d0, xval))
    if (ms == 6) then
      if (x < 1.d0 / 3.d0) then
        u = 3.d0 * x
        om = 1.d0 - u
        basis(1) = om * om * om
        basis(2) = u * (3.d0 + u * (-4.5d0 + 1.75d0 * u))
        basis(3) = u * u * (1.5d0 - (11.d0 / 12.d0) * u)
        basis(4) = (1.d0 / 6.d0) * u * u * u
        basis(5) = 0.d0
        basis(6) = 0.d0
      else if (x < 2.d0 / 3.d0) then
        u = 3.d0 * x - 1.d0
        om = 1.d0 - u
        basis(1) = 0.d0
        basis(2) = 0.25d0 * om * om * om
        basis(3) = (7.d0 / 12.d0) + u * (0.25d0 + u * (-1.25d0 + (7.d0 / 12.d0) * u))
        basis(4) = (1.d0 / 6.d0) + u * (0.5d0 + u * (0.5d0 - (7.d0 / 12.d0) * u))
        basis(5) = 0.25d0 * u * u * u
        basis(6) = 0.d0
      else
        u = 3.d0 * x - 2.d0
        om = 1.d0 - u
        basis(1) = 0.d0
        basis(2) = 0.d0
        basis(3) = (1.d0 / 6.d0) * om * om * om
        basis(4) = (7.d0 / 12.d0) + u * (-0.25d0 + u * (-1.25d0 + (11.d0 / 12.d0) * u))
        basis(5) = 0.25d0 + u * (0.75d0 + u * (0.75d0 - 1.75d0 * u))
        basis(6) = u * u * u
      end if
      return
    end if

    ! For other basis sizes, use the Cox-de Boor recursion with clamped
    ! endpoints. Only the last nonempty span includes its right endpoint.
    nint = ms - 3
    knots = 0.d0
    knots(1:4) = 0.d0
    do m = 1, nint - 1
      knots(4 + m) = dble(m) / dble(nint)
    end do
    knots(4 + nint : 4 + ms) = 1.d0

    ncurr = 0.d0
    lastv = 3 + nint
    do m = 1, ms + 3
      if (knots(m + 1) - knots(m) > 1.d-12) then
        if (m == lastv) then
          if (x >= knots(m) .and. x <= knots(m + 1)) ncurr(m) = 1.d0
        else
          if (x >= knots(m) .and. x < knots(m + 1)) ncurr(m) = 1.d0
        end if
      end if
    end do

    do deg = 1, 3
      nnext = 0.d0
      do m = 1, ms + 3 - deg
        d1 = knots(m + deg) - knots(m)
        if (d1 > 1.d-12) then
          t1 = ((x - knots(m)) / d1) * ncurr(m)
        else
          t1 = 0.d0
        end if
        d2 = knots(m + deg + 1) - knots(m + 1)
        if (d2 > 1.d-12) then
          t2 = ((knots(m + deg + 1) - x) / d2) * ncurr(m + 1)
        else
          t2 = 0.d0
        end if
        nnext(m) = t1 + t2
      end do
      ncurr = nnext
    end do
    basis(1:ms) = ncurr(1:ms)
  end subroutine eval_bspline_cubic


  pure subroutine eval_policy_v2(fam, d, n_var, nk, ms, td, use_hard, tau, theta, inv_r_pre, z, raw_u, n_units, act)
    integer(c_int), intent(in) :: fam, d, n_var, nk, ms, td, use_hard
    real(c_double), intent(in) :: tau, theta(n_var), inv_r_pre(nk * d), z(d)
    real(c_double), intent(out) :: raw_u
    integer(c_int), intent(out) :: n_units
    real(c_double), intent(out) :: act(512)

    integer :: k, j, off, ng, nl, eff_v, leaf, depth, node, bit, gv(15), pnode
    real(c_double) :: dist_sq, diff, r_norm, pos, b_loc(32), p_right(15), mu, lv, logit

    ! Codes 6 and 7 are optional constant and linear baselines outside the six study policies.
    if (fam == 6) then
      n_units = 1
      act(1) = 1.d0
      raw_u = theta(1)
      return
    end if

    if (fam == 7) then
      n_units = 1
      act(1) = 1.d0
      raw_u = theta(1)
      do j = 1, d
        raw_u = raw_u + theta(1 + j) * (z(j) - 0.5d0)
      end do
      return
    end if

    if (fam == 0 .or. fam == 1 .or. fam == 2) then
      ! Gaussian (0) and Wendland (1, 2) share the same scaled distance.
      ! Trend-Wendland (2) inserts d slopes between the bias and centers.
      n_units = nk
      raw_u = theta(1)
      off = 1
      if (fam == 2) then
        do j = 1, d
          raw_u = raw_u + theta(1 + j) * (z(j) - 0.5d0)
        end do
        off = 1 + d
      end if
      do k = 1, nk
        dist_sq = 0.d0
        do j = 1, d
          diff = (z(j) - theta(off + (k - 1) * d + j)) * inv_r_pre((k - 1) * d + j)
          dist_sq = dist_sq + diff * diff
        end do
        if (fam == 0) then
          act(k) = exp(-dist_sq)
        else
          ! The kernel contributes zero once the scaled distance reaches one.
          r_norm = sqrt(dist_sq)
          pos = max(0.d0, 1.d0 - r_norm)
          act(k) = (pos ** 4) * (4.d0 * r_norm + 1.d0)
        end if
        raw_u = raw_u + theta(off + 2 * nk * d + k) * act(k)
      end do
      return
    end if

    if (fam == 3) then
      ! Add one spline per input. Python scales the initial coefficients
      ! when sampling, so the simulator uses the stored values directly.
      n_units = d * ms
      raw_u = theta(1)
      do j = 1, d
        call eval_bspline_cubic(z(j), ms, b_loc(1:ms))
        do k = 1, ms
          act((j - 1) * ms + k) = b_loc(k)
          raw_u = raw_u + theta(1 + (j - 1) * ms + k) * b_loc(k)
        end do
      end do
      return
    end if

    if (fam == 4) then
      ! Each leaf's weight is the product of branch probabilities along its
      ! path. With hard routing only one leaf has weight one. Ties go left.
      ng = ishft(1, td) - 1
      nl = ishft(1, td)
      n_units = nl
      if (d == 1) then
        ! With a single input, theta starts with thresholds and each leaf
        ! needs only one slope, even though the tree has three levels.
        do k = 1, ng
          if (use_hard == 1) then
            if (z(1) > theta(k)) then; p_right(k) = 1.d0; else; p_right(k) = 0.d0; end if
          else
            logit = max(-40.d0, min(40.d0, (z(1) - theta(k)) / tau))
            p_right(k) = 1.d0 / (1.d0 + exp(-logit))
          end if
        end do
        raw_u = 0.d0
        do leaf = 0, nl - 1
          mu = 1.d0
          node = 1
          do depth = 1, td
            bit = ibits(leaf, td - depth, 1)
            if (bit == 1) then; mu = mu * p_right(node); else; mu = mu * (1.d0 - p_right(node)); end if
            node = 2 * node + bit
          end do
          act(leaf + 1) = mu
          lv = theta(ng + leaf + 1) + theta(ng + nl + leaf + 1) * (z(1) - 0.5d0)
          raw_u = raw_u + mu * lv
        end do
      else
        ! Each split selects an input. Leaf slopes follow the selected
        ! inputs in root-to-leaf order.
        eff_v = min(td, d)
        do k = 1, ng
          gv(k) = min(d, max(1, int(min(0.999999d0, max(0.d0, theta(k))) * dble(d)) + 1))
          if (use_hard == 1) then
            if (z(gv(k)) > theta(ng + k)) then; p_right(k) = 1.d0; else; p_right(k) = 0.d0; end if
          else
            logit = max(-40.d0, min(40.d0, (z(gv(k)) - theta(ng + k)) / tau))
            p_right(k) = 1.d0 / (1.d0 + exp(-logit))
          end if
        end do
        raw_u = 0.d0
        do leaf = 0, nl - 1
          mu = 1.d0
          node = 1
          lv = theta(2 * ng + leaf + 1)
          do depth = 1, td
            pnode = node
            bit = ibits(leaf, td - depth, 1)
            if (bit == 1) then; mu = mu * p_right(pnode); else; mu = mu * (1.d0 - p_right(pnode)); end if
            if (depth <= eff_v) then
              lv = lv + theta(2 * ng + nl + leaf * eff_v + depth) * (z(gv(pnode)) - 0.5d0)
            end if
            node = 2 * pnode + bit
          end do
          act(leaf + 1) = mu
          raw_u = raw_u + mu * lv
        end do
      end if
      return
    end if
  end subroutine eval_policy_v2

end module lake_v2_policylib_mod


subroutine eval_lake_v2_population( &
    n_pop, n_var, fam, d, nk, ms, td, use_hard, tau, x_scale, &
    n_samples, m_years, b, q, delta, alpha, pcrit, &
    theta_flat, inflows_flat, extra_flat, has_extra, &
    noise_flat, has_noise, calc_diag, objs_flat, diag_flat) &
    bind(C, name="eval_lake_v2_population")
  use iso_c_binding
  use omp_lib
  use lake_v2_policylib_mod
  implicit none
  !DEC$ ATTRIBUTES DLLEXPORT :: eval_lake_v2_population

  integer(c_int), value :: n_pop, n_var, fam, d, nk, ms, td, use_hard
  integer(c_int), value :: n_samples, m_years, has_extra, has_noise, calc_diag
  real(c_double), value :: tau, x_scale, b, q, delta, alpha, pcrit
  real(c_double), intent(in) :: theta_flat(n_var * n_pop)
  real(c_double), intent(in) :: inflows_flat(m_years * n_samples)
  real(c_double), intent(in) :: extra_flat(*)
  real(c_double), intent(in) :: noise_flat(*)
  real(c_double), intent(out) :: objs_flat(4 * n_pop)
  real(c_double), intent(out) :: diag_flat(6 * n_pop)

  integer :: p, s, t, k, n_ext, n_units, t0, cnt_w, tail_k, i_sort, j_sort, off_r, n_kd
  real(c_double) :: disc(256), theta_p(2048), inv_r_pre(1024), avg_p(256), x_hist(256), x_obs_h(256), dec(256)
  real(c_double) :: z(64), act(512), max_act(512), peak_s(2048), tmp_val, xq, r_ratio, u_gene
  real(c_double) :: util_sum, inert_muse, rel_sum, sym_inert, tv_sum, sat_cnt, oob_cnt
  real(c_double) :: x_prev, x_obs, raw_u, u_clip, inf_val, inf_obs, inv_scale, max_p_val, cvar_sum
  integer :: base_th, base_inf, base_ext, base_ns

  do t = 1, m_years
    disc(t) = delta ** (t - 1)
  end do
  inv_scale = 1.d0 / x_scale
  n_ext = max(0, d - 6)
  r_ratio = (3.d0 * sqrt(dble(d))) / 0.02d0
  n_kd = max(1, nk * d)

  !$OMP PARALLEL DO DEFAULT(PRIVATE) &
  !$OMP SHARED(n_pop, n_var, fam, d, nk, ms, td, use_hard, tau, inv_scale, r_ratio, n_kd, &
  !$OMP        n_samples, m_years, b, q, alpha, pcrit, disc, n_ext, &
  !$OMP        theta_flat, inflows_flat, extra_flat, has_extra, noise_flat, has_noise, &
  !$OMP        calc_diag, objs_flat, diag_flat) SCHEDULE(STATIC)
  do p = 1, n_pop
    base_th = (p - 1) * n_var
    theta_p(1:n_var) = theta_flat(base_th + 1 : base_th + n_var)
    if (fam == 0 .or. fam == 1 .or. fam == 2) then
      ! Decode each radius once per policy and reuse its reciprocal across
      ! all years and scenarios. The gene ranges from zero to one.
      off_r = 1 + merge(d, 0, fam == 2) + nk * d
      do k = 1, n_kd
        u_gene = max(0.d0, min(1.d0, theta_p(off_r + k)))
        inv_r_pre(k) = 1.d0 / (0.02d0 * (r_ratio ** u_gene))
      end do
    end if

    avg_p(1:m_years) = 0.d0
    util_sum = 0.d0
    inert_muse = 0.d0
    rel_sum = 0.d0
    sym_inert = 0.d0
    tv_sum = 0.d0
    sat_cnt = 0.d0
    oob_cnt = 0.d0
    max_act = 0.d0
    n_units = 1

    do s = 1, n_samples
      base_inf = (s - 1) * m_years
      ! Year 1 has a prescribed state and discharge. It counts toward
      ! reliability and utility. The first policy decision is in year 2.
      x_hist(1) = 0.d0
      x_obs_h(1) = 0.d0
      dec(1) = 0.10d0
      if (x_hist(1) < pcrit) rel_sum = rel_sum + 1.d0
      util_sum = util_sum + alpha * dec(1) * disc(1)

      do t = 2, m_years
        x_prev = x_hist(t - 1)
        if (has_noise /= 0) then
          base_ns = ((p - 1) * n_samples + (s - 1)) * m_years
          if (has_noise == 2) base_ns = base_inf
          x_obs = max(0.d0, x_prev * (1.d0 + noise_flat(base_ns + t - 1)))
        else
          x_obs = x_prev
        end if
        x_obs_h(t - 1) = x_obs

        ! B = 1 uses the most recent observation. B = 5 adds three lags
        ! and the mean of up to three available observations. Zero padding
        ! applies to missing lags only. Scaling can give values above one.
        z(1) = x_obs * inv_scale
        if (d > 1) then
          if (t - 2 >= 1) then; z(2) = x_obs_h(t - 2) * inv_scale; else; z(2) = 0.d0; end if
          if (t - 3 >= 1) then; z(3) = x_obs_h(t - 3) * inv_scale; else; z(3) = 0.d0; end if
          if (t - 4 >= 1) then; z(4) = x_obs_h(t - 4) * inv_scale; else; z(4) = 0.d0; end if
          t0 = max(1, t - 3)
          cnt_w = t - t0
          z(5) = (sum(x_obs_h(t0 : t - 1)) / dble(cnt_w)) * inv_scale
          ! The two lake presets pass only z(1:d), so neither uses z(6).
          inf_obs = inflows_flat(base_inf + t - 1)
          if (has_noise /= 0) then
            inf_obs = max(0.d0, inf_obs * (1.d0 + noise_flat(base_ns + t)))
          end if
          z(6) = max(0.d0, min(1.d0, inf_obs / 0.05d0))
          if (d > 6) then
            if (has_extra == 1) then
              base_ext = ((s - 1) * m_years + (t - 1)) * n_ext
              do k = 1, n_ext
                z(6 + k) = extra_flat(base_ext + k)
              end do
            else
              z(7:d) = 0.5d0
            end if
          end if
        end if

        call eval_policy_v2(fam, d, n_var, nk, ms, td, use_hard, tau, &
            theta_p(1:n_var), inv_r_pre(1:n_kd), z(1:d), raw_u, n_units, act)
        u_clip = max(0.01d0, min(0.10d0, 0.01d0 + 0.09d0 * raw_u))
        dec(t) = u_clip

        inf_val = inflows_flat(base_inf + t - 1)
        if (q == 2.d0) then
          xq = x_prev * x_prev
        else
          xq = x_prev ** q
        end if
        ! Phosphorus balance uses the actual state. The four terms are
        ! carryover, internal recycling, managed discharge and natural inflow.
        x_hist(t) = (1.d0 - b) * x_prev + xq / (1.d0 + xq) + u_clip + inf_val
        avg_p(t) = avg_p(t) + x_hist(t) / dble(n_samples)

        if (x_hist(t) < pcrit) rel_sum = rel_sum + 1.d0
        ! MUSEH2O inertia uses the signed change. Only increases of 0.02
        ! or more fail this test. The absolute change is diagnostic only.
        if (dec(t) - dec(t - 1) < 0.02d0) inert_muse = inert_muse + 1.d0
        util_sum = util_sum + alpha * u_clip * disc(t)

        if (calc_diag == 1) then
          if (abs(dec(t) - dec(t - 1)) < 0.02d0) sym_inert = sym_inert + 1.d0
          tv_sum = tv_sum + abs(dec(t) - dec(t - 1))
          if (u_clip <= 0.01d0 + 1.d-9 .or. u_clip >= 0.10d0 - 1.d-9) sat_cnt = sat_cnt + 1.d0
          if (any(z(1:d) < 0.d0 .or. z(1:d) > 1.d0)) oob_cnt = oob_cnt + 1.d0
          do k = 1, n_units
            if (act(k) > max_act(k)) max_act(k) = act(k)
          end do
        end if
      end do

      if (calc_diag == 1) then
        peak_s(s) = maxval(x_hist(1:m_years))
      end if
    end do

    ! Average concentrations across scenarios first, then take the peak
    ! over years. Individual scenario peaks feed only the tail diagnostic.
    max_p_val = maxval(avg_p(1:m_years))
    objs_flat(4 * (p - 1) + 1) = max_p_val
    objs_flat(4 * (p - 1) + 2) = util_sum / dble(n_samples)
    ! The objective divides the count of qualifying transitions by T, even
    ! though each T-year sequence contains only T - 1 discharge changes.
    objs_flat(4 * (p - 1) + 3) = inert_muse / dble(n_samples * m_years)
    objs_flat(4 * (p - 1) + 4) = rel_sum / dble(n_samples * m_years)

    if (calc_diag == 1) then
      tail_k = max(1, n_samples / 10)
      cvar_sum = 0.d0
      do i_sort = 1, tail_k
        do j_sort = i_sort + 1, n_samples
          if (peak_s(j_sort) > peak_s(i_sort)) then
            tmp_val = peak_s(i_sort)
            peak_s(i_sort) = peak_s(j_sort)
            peak_s(j_sort) = tmp_val
          end if
        end do
        cvar_sum = cvar_sum + peak_s(i_sort)
      end do

      diag_flat(6 * (p - 1) + 1) = sym_inert / dble(n_samples * (m_years - 1))
      diag_flat(6 * (p - 1) + 2) = (tv_sum / dble(n_samples * (m_years - 1))) / 0.09d0 * 100.d0
      diag_flat(6 * (p - 1) + 3) = cvar_sum / dble(tail_k)
      diag_flat(6 * (p - 1) + 4) = sat_cnt / dble(n_samples * (m_years - 1))
      diag_flat(6 * (p - 1) + 5) = oob_cnt / dble(n_samples * (m_years - 1))
      diag_flat(6 * (p - 1) + 6) = dble(count(max_act(1:n_units) < 0.01d0)) / dble(n_units)
    end if
  end do
  !$OMP END PARALLEL DO
end subroutine eval_lake_v2_population
