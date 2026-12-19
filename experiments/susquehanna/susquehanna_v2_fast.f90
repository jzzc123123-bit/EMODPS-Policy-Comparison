! Susquehanna reservoir operations. Policies set four flow targets every
! four hours. Hourly water balances couple Conowingo and Muddy Run.
! Each policy returns six objectives and, on request, eight diagnostics.

module susq_v2_policylib_mod
  use iso_c_binding
  implicit none

contains

  ! Extend the first or last segment linearly outside the tabulated range.
  pure real(c_double) function interp_lin(n, X, Y, xval)
    integer, intent(in) :: n
    real(c_double), intent(in) :: X(n), Y(n), xval
    integer :: i
    if (xval <= X(1)) then
      interp_lin = (xval - X(1)) * (Y(2) - Y(1)) / (X(2) - X(1)) + Y(1)
      return
    else if (xval >= X(n)) then
      interp_lin = Y(n) + (Y(n) - Y(n - 1)) / (X(n) - X(n - 1)) * (xval - X(n))
      return
    else
      do i = 1, n - 1
        if (xval >= X(i) .and. xval <= X(i + 1)) then
          if (X(i + 1) == X(i)) then
            interp_lin = Y(i)
          else
            interp_lin = Y(i) + (xval - X(i)) * (Y(i + 1) - Y(i)) / (X(i + 1) - X(i))
          end if
          return
        end if
      end do
      interp_lin = Y(n)
    end if
  end function interp_lin


  pure subroutine eval_bspline_cubic(xval, ms, basis)
    real(c_double), intent(in) :: xval
    integer(c_int), intent(in) :: ms
    real(c_double), intent(out) :: basis(ms)
    integer :: nint, m, deg, lastv
    real(c_double) :: x, u, om, knots(32), ncurr(32), nnext(32), d1, d2, t1, t2

    x = max(0.d0, min(1.d0, xval))
    ! The reservoir preset uses six basis functions on three equal spans.
    ! Other basis sizes use the Cox-de Boor recursion below.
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
        if (d1 > 1.d-12) then; t1 = ((x - knots(m)) / d1) * ncurr(m); else; t1 = 0.d0; end if
        d2 = knots(m + deg + 1) - knots(m + 1)
        if (d2 > 1.d-12) then; t2 = ((knots(m + deg + 1) - x) / d2) * ncurr(m + 1); else; t2 = 0.d0; end if
        nnext(m) = t1 + t2
      end do
      ncurr = nnext
    end do
    basis(1:ms) = ncurr(1:ms)
  end subroutine eval_bspline_cubic


  ! The flat parameter order follows Policy.layout in src/dps_policylib/policy.py.
  ! Outputs are normalized targets for the nuclear plant, Baltimore, Chester
  ! and the downstream release, in that order.
  pure subroutine eval_policy_4out_v2(fam, d, n_var, nk, ms, td, use_hard, tau, theta, inv_r_pre, z, &
                                      u_norm, n_units, act, step_sensors)
    integer(c_int), intent(in) :: fam, d, n_var, nk, ms, td, use_hard
    real(c_double), intent(in) :: tau, theta(n_var), inv_r_pre(nk * d), z(d)
    real(c_double), intent(out) :: u_norm(4), act(512), step_sensors
    integer(c_int), intent(out) :: n_units

    integer, parameter :: K_OUT = 4
    integer :: k, j, m_idx, off, ng, nl, eff_v, leaf, depth, node, pnode, bit, gv(15), seen(32)
    real(c_double) :: raw(4), dist_sq, diff, r_norm, pos, b_loc(32), p_right(15), mu, lv, logit

    act = 0.d0
    ! Native codes 6 and 7 provide optional constant and linear baselines.
    if (fam == 6) then
      n_units = 1
      act(1) = 1.d0
      step_sensors = 0.d0
      do m_idx = 1, K_OUT
        u_norm(m_idx) = max(0.d0, min(1.d0, theta(m_idx)))
      end do
      return
    end if

    if (fam == 7) then
      n_units = 1
      act(1) = 1.d0
      step_sensors = dble(d)
      raw(1:4) = theta(1:4)
      do j = 1, d
        do m_idx = 1, K_OUT
          raw(m_idx) = raw(m_idx) + theta(4 + (j - 1) * K_OUT + m_idx) * (z(j) - 0.5d0)
        end do
      end do
      do m_idx = 1, K_OUT
        u_norm(m_idx) = max(0.d0, min(1.d0, raw(m_idx)))
      end do
      return
    end if

    ! Gaussian (0), Wendland (1) and Trend-Wendland (2) share centers and
    ! radii across the four outputs. Each output has its own signed weights.
    if (fam == 0 .or. fam == 1 .or. fam == 2) then
      n_units = nk
      step_sensors = dble(d)
      raw(1:4) = theta(1:4)
      off = 4
      if (fam == 2) then
        do j = 1, d
          do m_idx = 1, K_OUT
            raw(m_idx) = raw(m_idx) + theta(off + (j - 1) * K_OUT + m_idx) * (z(j) - 0.5d0)
          end do
        end do
        off = off + d * K_OUT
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
          r_norm = sqrt(dist_sq)
          pos = max(0.d0, 1.d0 - r_norm)
          act(k) = (pos ** 4) * (4.d0 * r_norm + 1.d0)
        end if
        do m_idx = 1, K_OUT
          raw(m_idx) = raw(m_idx) + theta(off + 2 * nk * d + (k - 1) * K_OUT + m_idx) * act(k)
        end do
      end do
      do m_idx = 1, K_OUT
        u_norm(m_idx) = max(0.d0, min(1.d0, raw(m_idx)))
      end do
      return
    end if

    ! For each input and spline basis function, four consecutive
    ! coefficients give its contribution to the four targets.
    if (fam == 3) then
      n_units = d * ms
      step_sensors = dble(d)
      raw(1:4) = theta(1:4)
      off = 4
      do j = 1, d
        call eval_bspline_cubic(z(j), ms, b_loc(1:ms))
        do k = 1, ms
          act((j - 1) * ms + k) = b_loc(k)
          do m_idx = 1, K_OUT
            raw(m_idx) = raw(m_idx) + theta(off + ((j - 1) * ms + (k - 1)) * K_OUT + m_idx) * b_loc(k)
          end do
        end do
      end do
      do m_idx = 1, K_OUT
        u_norm(m_idx) = max(0.d0, min(1.d0, raw(m_idx)))
      end do
      return
    end if

    if (fam == 4) then
      ng = ishft(1, td) - 1
      nl = ishft(1, td)
      n_units = nl
      eff_v = min(td, d)
      ! Count distinct inputs used by all gates for soft routing and
      ! only those along the selected path for hard routing.
      seen(1:d) = 0
      do k = 1, ng
        gv(k) = min(d, max(1, int(min(0.999999d0, max(0.d0, theta(k))) * dble(d)) + 1))
        if (use_hard == 1) then
          if (z(gv(k)) > theta(ng + k)) then; p_right(k) = 1.d0; else; p_right(k) = 0.d0; end if
        else
          seen(gv(k)) = 1
          logit = max(-40.d0, min(40.d0, (z(gv(k)) - theta(ng + k)) / tau))
          p_right(k) = 1.d0 / (1.d0 + exp(-logit))
        end if
      end do

      if (use_hard == 1) then
        node = 1
        do depth = 1, td
          seen(gv(node)) = 1
          if (p_right(node) > 0.5d0) then
            node = 2 * node + 1
          else
            node = 2 * node
          end if
        end do
      end if
      step_sensors = dble(sum(seen(1:d)))

      raw = 0.d0
      ! Slopes follow the selectors, thresholds and leaf intercepts.
      ! Each leaf uses the first min(td, d) split variables along its path.
      off = 2 * ng + nl * K_OUT
      do leaf = 0, nl - 1
        mu = 1.d0
        node = 1
        do depth = 1, td
          pnode = node
          bit = ibits(leaf, td - depth, 1)
          if (bit == 1) then; mu = mu * p_right(pnode); else; mu = mu * (1.d0 - p_right(pnode)); end if
          node = 2 * pnode + bit
        end do
        act(leaf + 1) = mu
        if (mu > 1.d-15) then
          do m_idx = 1, K_OUT
            lv = theta(2 * ng + leaf * K_OUT + m_idx)
            node = 1
            do depth = 1, td
              pnode = node
              bit = ibits(leaf, td - depth, 1)
              if (depth <= eff_v) then
                lv = lv + theta(off + ((leaf * K_OUT + (m_idx - 1)) * eff_v) + depth) * (z(gv(pnode)) - 0.5d0)
              end if
              node = 2 * pnode + bit
            end do
            raw(m_idx) = raw(m_idx) + mu * lv
          end do
        end if
      end do
      do m_idx = 1, K_OUT
        u_norm(m_idx) = max(0.d0, min(1.d0, raw(m_idx)))
      end do
      return
    end if
  end subroutine eval_policy_4out_v2

end module susq_v2_policylib_mod


subroutine eval_susquehanna_v2_population( &
    n_pop, n_var, fam, d, nk, ms, td, use_hard, tau, &
    n_years, day0, init_co, init_mr, &
    lsv_co, lsv_mr, turb_co, tailw, spillw, turb_mr, &
    prices_flat, min_flow, h_ref_rec, w_atom, w_balt, w_ches, &
    inflow_co, inflow_lat, inflow_mr, evap_co, evap_mr, &
    extra_flat, has_extra, noise_flat, has_noise, &
    theta_flat, calc_diag, objs_flat, diag_flat) &
    bind(C, name="eval_susquehanna_v2_population")
  use iso_c_binding
  use omp_lib
  use susq_v2_policylib_mod
  implicit none
  !DEC$ ATTRIBUTES DLLEXPORT :: eval_susquehanna_v2_population

  integer(c_int), value :: n_pop, n_var, fam, d, nk, ms, td, use_hard
  integer(c_int), value :: n_years, day0, has_extra, has_noise, calc_diag
  real(c_double), value :: tau, init_co, init_mr
  real(c_double), intent(in) :: lsv_co(10, 3), lsv_mr(38, 3), turb_co(13, 3)
  real(c_double), intent(in) :: tailw(18, 2), spillw(8, 3), turb_mr(4)
  real(c_double), intent(in) :: prices_flat(365 * 24)
  real(c_double), intent(in) :: min_flow(365), h_ref_rec(365), w_atom(365), w_balt(365), w_ches(365)
  real(c_double), intent(in) :: inflow_co(365 * n_years), inflow_lat(365 * n_years), inflow_mr(365 * n_years)
  real(c_double), intent(in) :: evap_co(365 * n_years), evap_mr(365 * n_years)
  real(c_double), intent(in) :: extra_flat(*)
  real(c_double), intent(in) :: noise_flat(*)
  real(c_double), intent(in) :: theta_flat(n_var * n_pop)
  real(c_double), intent(out) :: objs_flat(6 * n_pop)
  real(c_double), intent(out) :: diag_flat(8 * n_pop)

  real(c_double), parameter :: GG = 9.81d0, GAMMA_H2O = 1000.d0, SIM_STEP = 3600.d0, LEAK = 800.d0
  real(c_double), parameter :: LOG_QMIN = 7.313220387090301d0
  real(c_double), parameter :: LOG_QSPAN1 = 5.298317366548036d0
  real(c_double), parameter :: LOG_QSPAN7 = 5.115995809754082d0
  integer :: p, t, j, h_step, H_tot, doy, dow, jj, c_hour, jt, n_units, k, n_ext, w0, w_cnt, step_idx, off_r, n_kd
  real(c_double) :: out_max(4), theta_p(2048), inv_r_pre(1024), z(32), u_norm(4), uu(4), prev_u(4), act(512), max_act(512)
  real(c_double) :: sto_co_day, lvl_co_day, sto_mr_day, lvl_mr_day
  real(c_double) :: sto_co_sub(7), lvl_co_sub(7), sto_mr_sub(7), lvl_mr_sub(7)
  real(c_double) :: sto_co_hr(5), lvl_co_hr(5), sto_mr_hr(5), lvl_mr_hr(5)
  real(c_double) :: rel_a_hr(4), rel_b_hr(4), rel_c_hr(4), rel_d_hr(4)
  real(c_double) :: rel_a_sub(6), rel_b_sub(6), rel_c_sub(6), rel_d_sub(6)
  real(c_double) :: qM_mr, qp, qt, qmax_A, qmax_B, qmax_C, qmax_D, qmin_D, spill_add, ws, surf_co, surf_mr, ev_loss_co, ev_loss_mr
  real(c_double) :: rev_co_sum, atom_rat_sum, balt_rat_sum, ches_rat_sum, env_sq_sum
  real(c_double) :: true_rec_viol, legacy_rec_viol, rec_tot_cnt, sensors_sum, step_sensors
  real(c_double) :: day_ra, day_rb, day_rc, day_rd, short_frac, deltaH, q_split, qturb, p_kw, sum_p
  real(c_double) :: tv_sum, sat_cnt, min_lvl_co, spill_hr_cnt, low_flow_cnt, q_prev, q_mean7, r_ratio, u_gene
  real(c_double) :: price_4h(6, 365), s_470_mr, tw_h
  integer :: n_steps_tot

  ! Scale withdrawal targets by each site's peak daily demand. The release
  ! scale of 85,412 cfs applies before the hourly spill rule.
  out_max(1) = maxval(w_atom)
  out_max(2) = maxval(w_balt)
  out_max(3) = maxval(w_ches)
  out_max(4) = 85412.d0
  s_470_mr = interp_lin(38, lsv_mr(:, 1), lsv_mr(:, 3), 470.d0) * 43560.d0
  H_tot = 365 * n_years
  n_steps_tot = H_tot * 6
  n_ext = max(0, d - 6)
  r_ratio = (3.d0 * sqrt(dble(d))) / 0.02d0
  n_kd = max(1, nk * d)

  ! Policies observe a four-hour average price. Revenue uses hourly prices.
  do doy = 1, 365
    do j = 0, 5
      price_4h(j + 1, doy) = 0.d0
      do h_step = 0, 3
        c_hour = 4 * j + h_step
        price_4h(j + 1, doy) = price_4h(j + 1, doy) + prices_flat(c_hour * 365 + doy) * 0.25d0
      end do
    end do
  end do

  !$OMP PARALLEL DO DEFAULT(PRIVATE) &
  !$OMP SHARED(n_pop, n_var, fam, d, nk, ms, td, use_hard, tau, r_ratio, n_kd, &
  !$OMP        n_years, day0, init_co, init_mr, H_tot, n_steps_tot, n_ext, &
  !$OMP        lsv_co, lsv_mr, turb_co, tailw, spillw, turb_mr, &
  !$OMP        prices_flat, price_4h, min_flow, h_ref_rec, w_atom, w_balt, w_ches, &
  !$OMP        inflow_co, inflow_lat, inflow_mr, evap_co, evap_mr, out_max, s_470_mr, &
  !$OMP        extra_flat, has_extra, noise_flat, has_noise, theta_flat, calc_diag, objs_flat, diag_flat) &
  !$OMP SCHEDULE(STATIC)
  do p = 1, n_pop
    theta_p(1:n_var) = theta_flat((p - 1) * n_var + 1 : p * n_var)
    if (fam == 0 .or. fam == 1 .or. fam == 2) then
      ! Cache inverse radii once per policy. The trend adds d slopes per
      ! output before the block of kernel centers.
      off_r = 4 + merge(4 * d, 0, fam == 2) + nk * d
      do k = 1, n_kd
        u_gene = max(0.d0, min(1.d0, theta_p(off_r + k)))
        inv_r_pre(k) = 1.d0 / (0.02d0 * (r_ratio ** u_gene))
      end do
    end if

    ! Convert storage from acre-feet to cubic feet for the hourly balances.
    lvl_co_day = init_co
    sto_co_day = interp_lin(10, lsv_co(:, 1), lsv_co(:, 3), lvl_co_day) * 43560.d0
    lvl_mr_day = init_mr
    sto_mr_day = interp_lin(38, lsv_mr(:, 1), lsv_mr(:, 3), lvl_mr_day) * 43560.d0

    rev_co_sum = 0.d0
    atom_rat_sum = 0.d0
    balt_rat_sum = 0.d0
    ches_rat_sum = 0.d0
    env_sq_sum = 0.d0
    true_rec_viol = 0.d0
    legacy_rec_viol = 0.d0
    ! The bundled 365-day target schedule repeats each year. Its 28 positive
    ! entries define the recreation days independently of the weekday index.
    rec_tot_cnt = dble(count(h_ref_rec > 0.d0) * n_years)
    if (sto_co_day < h_ref_rec(1)) legacy_rec_viol = legacy_rec_viol + 1.d0

    tv_sum = 0.d0
    sat_cnt = 0.d0
    min_lvl_co = lvl_co_day
    spill_hr_cnt = 0.d0
    low_flow_cnt = 0.d0
    sensors_sum = 0.d0
    max_act = 0.d0
    prev_u = 0.d0
    n_units = 1

    do t = 0, H_tot - 1
      dow = mod(day0 + t, 7)
      doy = mod(t, 365) + 1

      lvl_co_sub(1) = lvl_co_day
      sto_co_sub(1) = sto_co_day
      lvl_mr_sub(1) = lvl_mr_day
      sto_mr_sub(1) = sto_mr_day

      do j = 0, 5
        step_idx = t * 6 + j
        jj = mod(step_idx, 2190)

        ! B = 2 uses time of year and Conowingo level. B = 6 adds Muddy Run
        ! level, previous inflow, a seven-day inflow mean and electricity price.
        ! The remaining six inputs for B = 12 come from build_corr12_stream.
        z(1) = dble(jj) / 2189.d0
        z(2) = max(0.d0, min(1.d0, (lvl_co_sub(j + 1) - 90.d0) / 25.d0))
        if (d >= 3) z(3) = max(0.d0, min(1.d0, (lvl_mr_sub(j + 1) - 465.d0) / 55.d0))
        ! The day index t starts at zero. Entry t is yesterday's flow,
        ! except on the first day when entry 1 initializes the history.
        if (d >= 4) then
          if (t >= 1) then
            q_prev = max(1500.d0, inflow_co(t) + inflow_lat(t))
          else
            q_prev = max(1500.d0, inflow_co(1) + inflow_lat(1))
          end if
          z(4) = max(0.d0, min(1.d0, (log(q_prev) - LOG_QMIN) / LOG_QSPAN1))
        end if
        if (d >= 5) then
          w0 = max(1, t - 6)
          w_cnt = max(1, max(1, t) - w0 + 1)
          q_mean7 = max(1500.d0, (sum(inflow_co(w0 : max(1, t))) + sum(inflow_lat(w0 : max(1, t)))) / dble(w_cnt))
          z(5) = max(0.d0, min(1.d0, (log(q_mean7) - LOG_QMIN) / LOG_QSPAN7))
        end if
        if (d >= 6) then
          z(6) = max(0.d0, min(1.d0, (price_4h(j + 1, doy) - 15.d0) / 110.d0))
        end if
        if (d > 6) then
          if (has_extra == 1) then
            do k = 1, n_ext
              z(6 + k) = extra_flat(step_idx * n_ext + k)
            end do
          else
            z(7:d) = 0.5d0
          end if
        end if

        if (has_noise == 1) then
          do k = 2, d
            z(k) = max(0.d0, min(1.d0, z(k) + noise_flat(step_idx * d + k)))
          end do
        end if

        call eval_policy_4out_v2(fam, d, n_var, nk, ms, td, use_hard, tau, theta_p(1:n_var), &
                                 inv_r_pre(1:n_kd), z(1:d), u_norm, n_units, act, step_sensors)
        uu(1:4) = u_norm(1:4) * out_max(1:4)

        if (calc_diag == 1) then
          sensors_sum = sensors_sum + step_sensors
          if (step_idx > 0) then
            tv_sum = tv_sum + sum(abs(u_norm - prev_u)) * 0.25d0
          end if
          prev_u = u_norm
          sat_cnt = sat_cnt + dble(count(u_norm <= 1.d-9 .or. u_norm >= 1.d0 - 1.d-9)) * 0.25d0
          do k = 1, n_units
            if (act(k) > max_act(k)) max_act(k) = act(k)
          end do
        end if

        sto_co_hr(1) = sto_co_sub(j + 1)
        sto_mr_hr(1) = sto_mr_sub(j + 1)
        c_hour = 4 * j

        ! Hold targets fixed for four hours and recompute feasible flows
        ! each hour from the updated reservoir levels.
        do h_step = 1, 4
          lvl_co_hr(h_step) = interp_lin(10, lsv_co(:, 3), lsv_co(:, 1), sto_co_hr(h_step) / 43560.d0)
          lvl_mr_hr(h_step) = interp_lin(38, lsv_mr(:, 3), lsv_mr(:, 1), sto_mr_hr(h_step) / 43560.d0)
          if (lvl_co_hr(h_step) < min_lvl_co) min_lvl_co = lvl_co_hr(h_step)
          if (lvl_co_hr(h_step) > 110.2d0) spill_hr_cnt = spill_hr_cnt + 1.d0

          ! Muddy Run follows a fixed weekly schedule. Pumping (qp) moves
          ! water out of Conowingo and generation (qt) returns it.
          qM_mr = (interp_lin(38, lsv_mr(:, 1), lsv_mr(:, 3), lvl_mr_hr(h_step)) * 43560.d0 - s_470_mr) / 3600.d0
          qp = 0.d0
          qt = 0.d0
          if (dow == 0) then
            if (c_hour < 5 .or. c_hour >= 22) qp = 24800.d0
          else if (dow >= 1 .and. dow <= 4) then
            if (c_hour <= 6 .or. c_hour >= 21) qp = 24800.d0
            if ((c_hour >= 7 .and. c_hour <= 11) .or. (c_hour >= 17 .and. c_hour <= 20)) qt = min(32000.d0, qM_mr)
          else if (dow == 5) then
            if ((c_hour >= 7 .and. c_hour <= 11) .or. (c_hour >= 17 .and. c_hour <= 20)) qt = min(32000.d0, qM_mr)
          else if (dow == 6) then
            if (c_hour <= 6 .or. c_hour >= 22) qp = 24800.d0
          end if
          if (lvl_co_hr(h_step) < 104.7d0) qp = 0.d0
          if (lvl_mr_hr(h_step) < 470.d0) qt = 0.d0

          if (lvl_co_hr(h_step) <= 98.5d0) then; qmax_A = 0.d0; else; qmax_A = w_atom(doy); end if
          if (lvl_co_hr(h_step) <= 90.8d0) then; qmax_B = 0.d0; else; qmax_B = w_balt(doy); end if
          if (lvl_co_hr(h_step) <= 99.8d0) then; qmax_C = 0.d0; else; qmax_C = w_ches(doy); end if
          ! Above 110.2 ft the spillway curve fixes the total release.
          ! Below 105.5 ft the release is zero.
          qmax_D = 85412.d0
          qmin_D = 0.d0
          if (lvl_co_hr(h_step) > 110.2d0) then
            spill_add = interp_lin(8, spillw(:, 1), spillw(:, 2), lvl_co_hr(h_step)) + 85412.d0
            qmax_D = spill_add
            qmin_D = spill_add
          end if
          if (lvl_co_hr(h_step) < 105.5d0) qmax_D = 0.d0

          rel_a_hr(h_step) = min(qmax_A, max(0.d0, uu(1)))
          rel_b_hr(h_step) = min(qmax_B, max(0.d0, uu(2)))
          rel_c_hr(h_step) = min(qmax_C, max(0.d0, uu(3)))
          rel_d_hr(h_step) = min(qmax_D, max(qmin_D, uu(4)))
          ws = rel_a_hr(h_step) + rel_b_hr(h_step) + rel_c_hr(h_step)

          surf_co = interp_lin(10, lsv_co(:, 1), lsv_co(:, 2), lvl_co_hr(h_step)) * 43560.d0
          ev_loss_co = (evap_co(t + 1) * 0.08333d0) * surf_co / 86400.d0
          surf_mr = interp_lin(38, lsv_mr(:, 1), lsv_mr(:, 2), lvl_mr_hr(h_step)) * 43560.d0
          ev_loss_mr = (evap_mr(t + 1) * 0.08333d0) * surf_mr / 86400.d0

          ! Multiply net flow (ft^3/s) by 3,600 s. The two reservoirs
          ! account for the same pumped and generated flows with opposite signs.
          sto_mr_hr(h_step + 1) = sto_mr_hr(h_step) + SIM_STEP * (qp - qt + inflow_mr(t + 1) - ev_loss_mr)
          sto_co_hr(h_step + 1) = sto_co_hr(h_step) + SIM_STEP * ( &
              inflow_co(t + 1) + inflow_lat(t + 1) - rel_d_hr(h_step) - ws - ev_loss_co - qp + qt - LEAK)

          tw_h = interp_lin(18, tailw(:, 1), tailw(:, 2), rel_d_hr(h_step))
          deltaH = lvl_co_hr(h_step) - tw_h
          ! Allocate release across Conowingo turbines in order. Only flow
          ! through a turbine contributes to hourly generation and revenue.
          q_split = rel_d_hr(h_step)
          sum_p = 0.d0
          do jt = 1, 13
            if (q_split < turb_co(jt, 2)) then
              qturb = 0.d0
            else if (q_split > turb_co(jt, 1)) then
              qturb = turb_co(jt, 1)
            else
              qturb = q_split
            end if
            q_split = q_split - qturb
            p_kw = 0.79d0 * GG * GAMMA_H2O * (0.0283d0 * qturb) * (0.3048d0 * deltaH) / 1000.d0
            sum_p = sum_p + p_kw
          end do
          rev_co_sum = rev_co_sum + (sum_p / 1000.d0) * prices_flat(c_hour * 365 + doy)
          c_hour = c_hour + 1
        end do

        sto_co_sub(j + 2) = sto_co_hr(5)
        sto_mr_sub(j + 2) = sto_mr_hr(5)
        lvl_co_sub(j + 2) = interp_lin(10, lsv_co(:, 3), lsv_co(:, 1), sto_co_sub(j + 2) / 43560.d0)
        lvl_mr_sub(j + 2) = interp_lin(38, lsv_mr(:, 3), lsv_mr(:, 1), sto_mr_sub(j + 2) / 43560.d0)

        rel_a_sub(j + 1) = sum(rel_a_hr) / 4.d0
        rel_b_sub(j + 1) = sum(rel_b_hr) / 4.d0
        rel_c_sub(j + 1) = sum(rel_c_hr) / 4.d0
        rel_d_sub(j + 1) = sum(rel_d_hr) / 4.d0
      end do

      lvl_co_day = lvl_co_sub(7)
      sto_co_day = sto_co_sub(7)
      lvl_mr_day = lvl_mr_sub(7)
      sto_mr_day = sto_mr_sub(7)
      if (lvl_co_day < min_lvl_co) min_lvl_co = lvl_co_day

      day_ra = sum(rel_a_sub) / 6.d0
      day_rb = sum(rel_b_sub) / 6.d0
      day_rc = sum(rel_c_sub) / 6.d0
      day_rd = sum(rel_d_sub) / 6.d0

      ! Average each site's daily fraction of demand met. For environmental
      ! flows, square each day's fractional shortfall before averaging.
      atom_rat_sum = atom_rat_sum + day_ra / w_atom(doy)
      balt_rat_sum = balt_rat_sum + day_rb / w_balt(doy)
      ches_rat_sum = ches_rat_sum + day_rc / w_ches(doy)
      short_frac = max(0.d0, (min_flow(doy) - day_rd) / min_flow(doy))
      if (day_rd < min_flow(doy)) low_flow_cnt = low_flow_cnt + 1.d0
      env_sq_sum = env_sq_sum + short_frac * short_frac

      ! Recreation reliability compares end-of-day level and target in feet.
      if (h_ref_rec(doy) > 0.d0 .and. lvl_co_day < h_ref_rec(doy)) true_rec_viol = true_rec_viol + 1.d0
      ! Keep the earlier storage-based comparison solely for diagnostic 7.
      if (sto_co_day < h_ref_rec(mod(t + 1, 365) + 1)) legacy_rec_viol = legacy_rec_viol + 1.d0
    end do

    ! Annualize revenue in millions of USD. The last objective uses only
    ! recreation days, while objectives 2-5 average over all simulated days.
    objs_flat(6 * (p - 1) + 1) = rev_co_sum / dble(n_years) / 1.d6
    objs_flat(6 * (p - 1) + 2) = atom_rat_sum / dble(H_tot)
    objs_flat(6 * (p - 1) + 3) = balt_rat_sum / dble(H_tot)
    objs_flat(6 * (p - 1) + 4) = ches_rat_sum / dble(H_tot)
    objs_flat(6 * (p - 1) + 5) = env_sq_sum / dble(H_tot)
    objs_flat(6 * (p - 1) + 6) = 1.d0 - true_rec_viol / rec_tot_cnt

    if (calc_diag == 1) then
      diag_flat(8 * (p - 1) + 1) = (tv_sum / dble(max(1, n_steps_tot - 1))) * 100.d0
      diag_flat(8 * (p - 1) + 2) = sat_cnt / dble(n_steps_tot)
      diag_flat(8 * (p - 1) + 3) = dble(count(max_act(1:n_units) < 0.01d0)) / dble(n_units)
      diag_flat(8 * (p - 1) + 4) = min_lvl_co
      diag_flat(8 * (p - 1) + 5) = spill_hr_cnt / dble(H_tot * 24)
      diag_flat(8 * (p - 1) + 6) = low_flow_cnt / dble(H_tot)
      diag_flat(8 * (p - 1) + 7) = 1.d0 - legacy_rec_viol / rec_tot_cnt
      diag_flat(8 * (p - 1) + 8) = sensors_sum / dble(n_steps_tot)
    end if
  end do
  !$OMP END PARALLEL DO
end subroutine eval_susquehanna_v2_population


subroutine eval_qmc_hv_6d(n_front, n_qmc, box_vol, front_flat, qmc_flat, hv_out) &
    bind(C, name="eval_qmc_hv_6d")
  use iso_c_binding
  use omp_lib
  implicit none
  !DEC$ ATTRIBUTES DLLEXPORT :: eval_qmc_hv_6d

  integer(c_int), value :: n_front, n_qmc
  real(c_double), value :: box_vol
  real(c_double), intent(in) :: front_flat(6 * n_front)
  real(c_double), intent(in) :: qmc_flat(6 * n_qmc)
  real(c_double), intent(out) :: hv_out

  integer :: m, i, dom_cnt, q_off, f_off
  real(c_double) :: q1, q2, q3, q4, q5, q6

  if (n_front <= 0 .or. n_qmc <= 0) then
    hv_out = 0.d0
    return
  end if

  ! Each Sobol point belongs to the dominated region if at least one
  ! archive member is no worse in all six minimization objectives.
  dom_cnt = 0
  !$OMP PARALLEL DO DEFAULT(PRIVATE) SHARED(n_front, n_qmc, front_flat, qmc_flat) &
  !$OMP REDUCTION(+:dom_cnt) SCHEDULE(STATIC)
  do m = 1, n_qmc
    q_off = 6 * (m - 1)
    q1 = qmc_flat(q_off + 1); q2 = qmc_flat(q_off + 2); q3 = qmc_flat(q_off + 3)
    q4 = qmc_flat(q_off + 4); q5 = qmc_flat(q_off + 5); q6 = qmc_flat(q_off + 6)
    do i = 1, n_front
      f_off = 6 * (i - 1)
      if (front_flat(f_off + 1) <= q1) then
        if (front_flat(f_off + 2) <= q2) then
          if (front_flat(f_off + 3) <= q3) then
            if (front_flat(f_off + 4) <= q4) then
              if (front_flat(f_off + 5) <= q5) then
                if (front_flat(f_off + 6) <= q6) then
                  dom_cnt = dom_cnt + 1
                  exit
                end if
              end if
            end if
          end if
        end if
      end if
    end do
  end do
  !$OMP END PARALLEL DO
  hv_out = box_vol * (dble(dom_cnt) / dble(n_qmc))
end subroutine eval_qmc_hv_6d
