"""Causal rule-based variants. Only public observations and Crown state are used."""
import math
from nextgen_crown_v6 import NextGenCrownV6Policy


class OccRelax6(NextGenCrownV6Policy):
    name = "occ6"
    DEFAULTS = dict(NextGenCrownV6Policy.DEFAULTS, occ_release_cold_k=6.0)


class WeatherCtrlY(NextGenCrownV6Policy):
    name = "weather"

    def reset(self):
        super().reset()
        self.oat_ema = None
        self.cold_weather = False
        self.weather_step = None
        self.slack_active = False

    def _update_weather(self, oat):
        if not math.isfinite(oat) or not -80.0 <= oat <= 65.0:
            return
        if self.oat_ema is None:
            self.oat_ema = oat
            self.cold_weather = oat < -16.0
        else:
            self.oat_ema += (oat - self.oat_ema) / 288.0
            if self.oat_ema < -18.0:
                self.cold_weather = True
            elif self.oat_ema > -14.0:
                self.cold_weather = False

    def _band(self, obs, temperature):
        # Crown reads the current outdoor sensors before computing the band.
        if self.weather_step != self.step_count:
            self.weather_step = self.step_count
            self.slack_active = False
            if self.outside_obs:
                self._update_weather(float(self._cur_oat_c))
        return super()._band(obs, temperature)

    def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
        apply = super()._apply_ctrly_morning_start
        remaining = (self.start_hour - float(self.plan_hour)) % 24.0
        if not (self.cold_weather and -80 <= self._cur_oat_c < -5 and
                0 < remaining <= self.parameters["y_window_hours"] and
                (soon or self._is_confirmed_weekday(obs_arr))):
            return apply(obs_arr, temperature, low, high, soon)
        # Adjust the trigger only. Retain the original lead cap and comfort guards.
        self.slack_active = True
        old = self.parameters["y_slack_hours"]
        try:
            self.parameters["y_slack_hours"] = old + 10.0 / 60.0
            return apply(obs_arr, temperature, low, high, soon)
        finally:
            self.parameters["y_slack_hours"] = old


class Combined(WeatherCtrlY):
    name = "combined"
    DEFAULTS = dict(WeatherCtrlY.DEFAULTS, occ_release_cold_k=6.0)
