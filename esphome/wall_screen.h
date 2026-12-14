// Data the wall screen reads from Home Assistant at run time (sensor.room_climate_wall_screen), so rooms, names, weights,
// weight steps, hold times and the temperature range follow the controller without recompiling this firmware.
#pragma once
#include <cmath>
#include <string>
#include <vector>
#include "esphome/components/json/json_util.h"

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
}  // namespace ws
