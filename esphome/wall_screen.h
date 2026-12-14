// Data the wall screen reads from Home Assistant at run time (sensor.room_climate_wall_screen), so rooms, names, weights,
// weight steps, hold times and the temperature range follow the controller without recompiling this firmware.
#pragma once
#include <cmath>
#include <string>
#include <vector>
#include "esphome/components/json/json_util.h"
#include <map>
#include "lvgl.h"

namespace ws {
struct Room {
  std::string id, name;
  float temp = NAN, target = NAN, weight = NAN, hold = NAN;
  std::string mode, act;  // the serving unit's mode and what it is doing (heat / cool / dry / off ...; heating / cooling / idle ...)
};
struct Shape {
  std::string id;
  int floor = 0;
  float x = 0, y = 0, w = 0, h = 0;
};
struct State {
  std::vector<Room> rooms;
  std::vector<Shape> shapes;
  std::string house;
  std::vector<std::pair<int, std::string>> floor_names;
  std::vector<float> ladder{0.f, 2.f, 10.f};  // the priority tiers (core.WEIGHT_LADDER)
  std::vector<std::string> tiers{"Don't care", "Care", "Really care"};  // their names (core.PRIORITY_TIERS)
  std::vector<float> hours{1.f, 2.f, 4.f, 8.f};
  int tmin = 55, tmax = 85;
  float ref = 1.0f;
};
inline State S;

inline float num(JsonVariantConst v) { return v.is<float>() ? v.as<float>() : NAN; }

inline void parse_rooms(const std::string &text) {
  esphome::json::parse_json(text, [](JsonObject root) -> bool {
    std::vector<Room> out;
    for (JsonObject o : root["rooms"].as<JsonArray>()) {
      Room r;
      r.id = o["id"] | "";
      r.name = o["name"] | "";
      r.temp = num(o["temp"]);
      r.target = num(o["target"]);
      r.weight = num(o["weight"]);
      float h = num(o["hold"]);
      r.hold = h;
      r.mode = o["mode"] | "";
      r.act = o["act"] | "";
      out.push_back(r);
    }
    S.house = root["house"] | "";
    if (!out.empty()) S.rooms = out;
    return true;
  });
}

inline void parse_shapes(const std::string &text) {
  esphome::json::parse_json(text, [](JsonObject root) -> bool {
    std::vector<Shape> out;
    for (JsonObject o : root["shapes"].as<JsonArray>()) {
      Shape sh;
      sh.id = o["id"] | "";
      sh.floor = o["f"] | 0;
      sh.x = o["x"].as<float>(); sh.y = o["y"].as<float>(); sh.w = o["w"].as<float>(); sh.h = o["h"].as<float>();
      out.push_back(sh);
    }
    if (!out.empty()) S.shapes = out;
    std::vector<std::pair<int, std::string>> names;
    for (JsonPair kv : root["names"].as<JsonObject>()) names.push_back({atoi(kv.key().c_str()), std::string(kv.value().as<const char *>())});
    if (!names.empty()) S.floor_names = names;
    return true;
  });
}

inline void parse_config(const std::string &text) {
  esphome::json::parse_json(text, [](JsonObject root) -> bool {
    // The tiers come as steps plus names; a ladder without names is the old 9-step one (Room Climate before the tiers):
    // keep the built-in Don't care / Care / Really care then.
    std::vector<float> l;
    for (JsonVariant v : root["ladder"].as<JsonArray>()) l.push_back(v.as<float>());
    std::vector<std::string> t;
    for (JsonVariant v : root["tiers"].as<JsonArray>()) t.push_back(v.as<std::string>());
    if (!l.empty() && t.size() == l.size()) { S.ladder = l; S.tiers = t; }
    std::vector<float> h;
    for (JsonVariant v : root["hours"].as<JsonArray>()) h.push_back(v.as<float>());
    while (h.size() < 4 && !h.empty()) h.push_back(h.back());
    if (h.size() >= 4) { h.resize(4); S.hours = h; }
    if (root["tmin"].is<int>()) S.tmin = (int) root["tmin"].as<float>();
    if (root["tmax"].is<int>()) S.tmax = (int) root["tmax"].as<float>();
    if (root["ref"].is<float>()) S.ref = root["ref"].as<float>();
    return true;
  });
}

inline int n_rooms() { return (int) S.rooms.size(); }
inline const Room *room(int i) { return (i >= 0 && i < n_rooms()) ? &S.rooms[i] : nullptr; }
inline std::string room_name(int i) { auto r = room(i); return r ? r->name : std::string("..."); }
inline std::string room_id(int i) { auto r = room(i); return r ? r->id : std::string(""); }
inline float cur_temp(int i) { auto r = room(i); return r ? r->temp : NAN; }
inline float cur_target(int i) { auto r = room(i); return r ? r->target : NAN; }
inline float cur_weight(int i) { auto r = room(i); return r ? r->weight : NAN; }
inline float cur_hold(int i) { auto r = room(i); return r ? r->hold : NAN; }

inline int n_rungs() { return (int) S.ladder.size(); }
inline float rung(int k) { return S.ladder[k < 0 ? 0 : (k >= n_rungs() ? n_rungs() - 1 : k)]; }
// The tier a weight belongs to: 0 is "don't care" (when the ladder has a 0), otherwise the nearest positive step on a log
// scale (with 0, 2, 10: anything below ~4.5 is "care", as on the card). An unknown weight shows as the middle tier.
inline int nearest_rung(float w) {
  int idx = -1;
  if (std::isnan(w)) return n_rungs() / 2;
  if (w <= 0) {
    for (int k = 0; k < n_rungs(); k++) if (S.ladder[k] <= 0) return k;
  }
  float best = 1e9f;
  for (int k = 0; k < n_rungs(); k++) {
    if (S.ladder[k] <= 0) continue;
    float d = fabsf(logf(S.ladder[k] / fmaxf(w, 1e-3f)));
    if (d < best) { best = d; idx = k; }
  }
  return idx < 0 ? 0 : idx;
}
inline std::string tier_name(int k) {
  if (k >= 0 && k < (int) S.tiers.size()) return S.tiers[k];
  char b[16]; snprintf(b, sizeof(b), "%g", rung(k)); return std::string(b);
}
inline float hours(int k) { return S.hours[k < 0 ? 0 : (k > 3 ? 3 : k)]; }

// ---- mini floor plan (display only): the selected room's floor, scaled into a small box, with the selected room marked ----
constexpr int MAP_X = 172, MAP_Y = 86, MAP_W = 136, MAP_H = 112;
struct Rect { int x = 0, y = 0, w = 0, h = 0; bool ok = false; };
inline int floor_of(int cur) {
  std::string id = room_id(cur);
  for (auto &sh : S.shapes) if (sh.id == id) return sh.floor;
  return 0;
}
inline bool box_of(int floor, float &minx, float &miny, float &sc, float &offx, float &offy) {
  float maxx = -1e9f, maxy = -1e9f;
  minx = 1e9f; miny = 1e9f;
  int n = 0;
  for (auto &sh : S.shapes) if (sh.floor == floor) {
    minx = fminf(minx, sh.x); miny = fminf(miny, sh.y); maxx = fmaxf(maxx, sh.x + sh.w); maxy = fmaxf(maxy, sh.y + sh.h); n++;
  }
  if (n == 0 || maxx <= minx || maxy <= miny) return false;
  sc = fminf((MAP_W - 4) / (maxx - minx), (MAP_H - 4) / (maxy - miny));
  offx = MAP_X + (MAP_W - (maxx - minx) * sc) / 2;
  offy = MAP_Y + (MAP_H - (maxy - miny) * sc) / 2;
  return true;
}
inline Rect rect_of(const Shape &sh, float minx, float miny, float sc, float offx, float offy) {
  Rect r;
  r.x = (int) lroundf(offx + (sh.x - minx) * sc) + 1;
  r.y = (int) lroundf(offy + (sh.y - miny) * sc) + 1;
  r.w = (int) fmaxf(3.f, lroundf(sh.w * sc) - 2);
  r.h = (int) fmaxf(3.f, lroundf(sh.h * sc) - 2);
  r.ok = true;
  return r;
}
// the k-th room outline on the current room's floor (ok = false past the last one)
inline Rect map_rect(int k, int cur) {
  int f = floor_of(cur);
  float minx, miny, sc, ox, oy;
  if (f == 0 || !box_of(f, minx, miny, sc, ox, oy)) return Rect();
  int i = 0;
  for (auto &sh : S.shapes) if (sh.floor == f) { if (i++ == k) return rect_of(sh, minx, miny, sc, ox, oy); }
  return Rect();
}
inline Rect map_sel(int cur) {
  int f = floor_of(cur);
  float minx, miny, sc, ox, oy;
  if (f == 0 || !box_of(f, minx, miny, sc, ox, oy)) return Rect();
  std::string id = room_id(cur);
  for (auto &sh : S.shapes) if (sh.id == id) return rect_of(sh, minx, miny, sc, ox, oy);
  return Rect();
}

// ---- what the selected room's unit is doing, as an icon and a word ----
struct View { const char *glyph; const char *text; int cls; };   // cls: 0 heating 1 cooling 2 drying 3 fan 4 idle 5 off 6 no unit
inline View view(int cur) {
  auto r = room(cur);
  if (!r || r->mode == "unavailable" || r->mode == "unknown" || r->mode.empty()) return {"\U000F05D6", "No unit", 6};
  const std::string &a = r->act, &m = r->mode;
  if (a == "heating") return {"\U000F0238", "Heating", 0};
  if (a == "cooling") return {"\U000F0717", "Cooling", 1};
  if (a == "drying" || m == "dry") return {"\U000F058E", "Drying", 2};
  if (a == "fan" || m == "fan_only") return {"\U000F0210", "Fan", 3};
  if (m == "off" || a == "off") return {"\U000F0425", "Off", 5};
  static std::string idle;
  idle = "Idle";
  if (m == "heat") idle += " (heat)"; else if (m == "cool") idle += " (cool)"; else if (m == "heat_cool" || m == "auto") idle += " (auto)";
  return {"\U000F03E6", idle.c_str(), 4};
}
// The alarm panel's state in words, for the security pages.
inline std::string alarm_text(const std::string &s) {
  if (s == "disarmed") return "Disarmed";
  if (s == "arming") return "Arming...";
  if (s == "armed_away") return "Armed away";
  if (s == "armed_home") return "Armed home";
  if (s == "armed_night") return "Armed night";
  if (s == "armed_vacation") return "Armed vacation";
  if (s == "pending") return "Enter code to disarm";
  if (s == "triggered") return "ALARM";
  if (s == "unavailable" || s == "unknown") return "Security unavailable";
  return s;
}
inline std::string floor_name(int f) {
  for (auto &p : S.floor_names) if (p.first == f) return p.second;
  return f > 0 ? "Floor " + std::to_string(f) : std::string("");
}

// ---- the room chart: measured vs target vs predicted, 6 h back to 2 h ahead (sensor attribute chart_json) ----
struct Series { std::vector<int> m, g, p; };  // tenths of a degree F, 0 = none
struct Chart { int step = 10, now = 36; std::map<std::string, Series> rooms; };
inline Chart C;

inline void parse_chart(const std::string &text) {
  esphome::json::parse_json(text, [](JsonObject root) -> bool {
    Chart c;
    c.step = root["step"] | 10;
    c.now = root["now"] | 36;
    for (JsonPair kv : root["rooms"].as<JsonObject>()) {
      Series s;
      for (JsonVariant v : kv.value()["m"].as<JsonArray>()) s.m.push_back(v.as<int>());
      for (JsonVariant v : kv.value()["g"].as<JsonArray>()) s.g.push_back(v.as<int>());
      for (JsonVariant v : kv.value()["p"].as<JsonArray>()) s.p.push_back(v.as<int>());
      c.rooms[kv.key().c_str()] = s;
    }
    if (!c.rooms.empty()) C = c;
    return true;
  });
}

constexpr int CH_W = 400, CH_H = 250, CH_L = 40;  // plot area inside the chart box (left margin for the axis labels)
struct ChartObjs {
  lv_obj_t *line[3] = {nullptr, nullptr, nullptr};
  lv_obj_t *now_line = nullptr, *ylab[4] = {}, *xlab[5] = {};
  std::vector<lv_point_precise_t> pts[3];
  lv_point_precise_t now_pts[2];
};
inline ChartObjs CO;

inline lv_obj_t *mk_label(lv_obj_t *box, uint32_t color) {
  lv_obj_t *l = lv_label_create(box);
  lv_obj_set_style_text_color(l, lv_color_hex(color), 0);
  lv_obj_set_style_text_font(l, &lv_font_montserrat_16, 0);
  return l;
}

// Draws the selected room's chart into `box`; returns a one-line summary (now / target / in 1 h) for a label.
inline std::string draw_chart(lv_obj_t *box, const std::string &room) {
  static const uint32_t COLORS[3] = {0xFFFFFF, 0x5cc0ff, 0xffa64d};  // measured, target, predicted
  if (CO.line[0] == nullptr) {
    for (int k = 0; k < 3; k++) {
      CO.line[k] = lv_line_create(box);
      lv_obj_set_style_line_color(CO.line[k], lv_color_hex(COLORS[k]), 0);
      lv_obj_set_style_line_width(CO.line[k], k == 0 ? 4 : 3, 0);
      lv_obj_set_style_line_rounded(CO.line[k], true, 0);
      if (k == 1) { lv_obj_set_style_line_dash_width(CO.line[k], 10, 0); lv_obj_set_style_line_dash_gap(CO.line[k], 6, 0); }
    }
    CO.now_line = lv_line_create(box);
    lv_obj_set_style_line_color(CO.now_line, lv_color_hex(0x5d6f8a), 0);
    lv_obj_set_style_line_width(CO.now_line, 2, 0);
    for (auto &l : CO.ylab) l = mk_label(box, 0x8d99ad);
    for (auto &l : CO.xlab) l = mk_label(box, 0x8d99ad);
  }
  auto it = C.rooms.find(room);
  if (it == C.rooms.end() || it->second.g.empty()) {
    for (int k = 0; k < 3; k++) lv_line_set_points(CO.line[k], nullptr, 0);
    return "No chart data yet";
  }
  const Series &s = it->second;
  const std::vector<int> *ser[3] = {&s.m, &s.g, &s.p};
  int n = (int) s.g.size();
  int lo = 100000, hi = -100000;
  for (auto *v : ser) for (int x : *v) if (x > 0) { lo = std::min(lo, x); hi = std::max(hi, x); }
  lo = (lo / 10) * 10 - 5; hi = ((hi + 9) / 10) * 10 + 5;            // whole degrees, half a degree of room
  if (hi - lo < 40) { int mid = (hi + lo) / 2; lo = mid - 20; hi = mid + 20; }
  auto X = [&](int k) { return (float) CH_L + (float) k * CH_W / (float) (n - 1); };
  auto Y = [&](int v) { return (float) CH_H - (float) (v - lo) * CH_H / (float) (hi - lo); };
  for (int k = 0; k < 3; k++) {
    CO.pts[k].clear();
    for (int i = 0; i < (int) ser[k]->size(); i++) {
      int v = (*ser[k])[i];
      if (v > 0) CO.pts[k].push_back({(lv_value_precise_t) X(i), (lv_value_precise_t) Y(v)});
    }
    lv_line_set_points(CO.line[k], CO.pts[k].data(), (uint32_t) CO.pts[k].size());
  }
  CO.now_pts[0] = {(lv_value_precise_t) X(C.now), 0};
  CO.now_pts[1] = {(lv_value_precise_t) X(C.now), (lv_value_precise_t) CH_H};
  lv_line_set_points(CO.now_line, CO.now_pts, 2);
  for (int j = 0; j < 4; j++) {                                        // four temperatures up the left side
    int v = lo + (hi - lo) * j / 3;
    char b[12]; snprintf(b, sizeof(b), "%.0f", v / 10.0f);
    lv_label_set_text(CO.ylab[j], b);
    lv_obj_set_pos(CO.ylab[j], 0, (int) Y(v) - 9);
  }
  const int marks[5] = {0, C.now / 3, 2 * C.now / 3, C.now, n - 1};   // -6 h, -4 h, -2 h, now, +2 h
  for (int j = 0; j < 5; j++) {
    int mins = (marks[j] - C.now) * C.step;
    char b[12];
    if (mins == 0) snprintf(b, sizeof(b), "now"); else snprintf(b, sizeof(b), "%+dh", mins / 60);
    lv_label_set_text(CO.xlab[j], b);
    lv_obj_set_pos(CO.xlab[j], (int) X(marks[j]) - 14, CH_H + 6);
  }
  auto at = [&](const std::vector<int> &v, int i) { return (i >= 0 && i < (int) v.size() && v[i] > 0) ? v[i] / 10.0f : NAN; };
  float now_m = NAN;
  for (int i = C.now; i >= 0 && std::isnan(now_m); i--) now_m = at(s.m, i);
  float tg = at(s.g, C.now), in1 = at(s.p, C.now + 60 / C.step);
  char b[96];
  char a[16], t[16], p[16];
  if (std::isnan(now_m)) snprintf(a, sizeof(a), "--"); else snprintf(a, sizeof(a), "%.1f\u00b0", now_m);
  if (std::isnan(tg)) snprintf(t, sizeof(t), "--"); else snprintf(t, sizeof(t), "%.1f\u00b0", tg);
  if (std::isnan(in1)) snprintf(p, sizeof(p), "--"); else snprintf(p, sizeof(p), "%.1f\u00b0", in1);
  snprintf(b, sizeof(b), "Now %s   Target %s   In 1 h %s", a, t, p);
  return b;
}
}  // namespace ws
