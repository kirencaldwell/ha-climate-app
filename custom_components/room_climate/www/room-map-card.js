/* Room map card: tap a room on the floorplan, set target / priority / hold, and edit its schedule on a curve.
 * Resource: /room_climate_static/room-map-card.js (type: module)
 * Card config:  type: custom:room-map-card
 *               floorplan: /local/floorplan.svg   # optional; a placeholder grid is drawn otherwise
 *               # Optional: one image holding several floors. Room shapes are then in image pixels.
 *               image_size: [1280, 960]
 *               floor_views: {2: {x: 440, y: 60, w: 400, h: 710}, 3: {...}}   # crop shown per floor
 *               theme: tech                       # stylized dark schematic drawn from room shapes (no image needed)
 *               north: left                       # up | down | left | right: draws a north arrow
 *               admin: true                       # the admin view: unit control buttons, experiments, Diagnostics and
 *                                                 # the Model page (left out of the everyday view)
 *               floors: all                       # every floor side by side (wraps on a phone) instead of floor tabs
 *               floor_order: [2, 3, 1]            # order for floors: all (default ascending by floor number)
 *               room_popup: true                  # a tapped room opens in a pop-up card (default on with compact)
 *               compact: true                     # everyday view without the Heat pumps tiles / Most important rooms; a tapped room still opens
 *               overlays: [{entity, kind: button|contact, floor, label}]   # read-only markers placed from the admin view
 * Rooms without a `unit` are monitor-only (shown in blue on the tech theme).
 */
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const TEMP_MIN = 55, TEMP_MAX = 85;  // schedule editor range (F)
// The chart editor edits either schedule: what each point's value is, its range and gridlines, and how it's shown.
// A room's weight is an exchange rate between rooms' errors: 1 °F of error in a weight-w room costs as much as w °F in a
// weight-1 room, i.e. the room is allowed 1/√w °F. The weight schedule is edited on this ladder (by index).
const LADDER = [0.5, 1, 2, 3, 4, 5, 10, 25, 100];
const nearestRung = w => LADDER.reduce((b, v, i) => Math.abs(Math.log(v / w)) < Math.abs(Math.log(LADDER[b] / w)) ? i : b, 0);
const allowable = w => +(1 / Math.sqrt(Math.max(w, 0.01))).toFixed(2);
const fmtW = w => `${+(+w).toFixed(2)}`;
const pipsOn = w => Math.min(5, Math.ceil(Math.log2(w + 1)));
const pipsHtml = w => `<span class="rc-pips" title="Weight ${fmtW(w)} · allowed error ±${allowable(w)}°">${[1, 2, 3, 4, 5].map(n => `<b class="${n <= pipsOn(w) ? "on" : ""}"></b>`).join("")}</span>`;
const SCHED_KINDS = {
  temp: { key: "schedule", field: "temp", title: "Schedule", color: "#3fa9ff", lo: TEMP_MIN, hi: TEMP_MAX, grid: 5, fmt: v => `${v}°`, def: r => r.default_temp,
          hint: "The temperature holds until the next point" },
  prio: { key: "priority_schedule", field: "priority", title: "Weight schedule", color: "#b692f6", lo: 0, hi: LADDER.length - 1, grid: 1, fmt: v => `w${LADDER[v]}`, def: r => nearestRung(r.priority),
          enc: w => nearestRung(w), dec: v => LADDER[v],
          hint: "The weight holds until the next point. A room of weight w is allowed about 1/√w °F of error (1 → 1°, 4 → 0.5°, 25 → 0.2°); the planner trades errors between rooms at that rate" },
};

const toMin = s => { const [h, m] = s.split(":"); return +h * 60 + +m; };
const toHHMM = m => `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
const fmtTime = m => { const h = Math.floor(m / 60), mm = String(m % 60).padStart(2, "0"); return `${h % 12 || 12}:${mm} ${h < 12 ? "AM" : "PM"}`; };
const todayIdx = () => (new Date().getDay() + 6) % 7;  // Mon=0
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
// Chart line tiers, so the eye goes to what matters:
//   main: what really happened (thick, text colour, outlined, drawn on top)
//   key:  the model's version to compare against it (coloured, medium)
//   ref:  baselines and context (thin, faded grey)
const TIERS = { main: { w: 3, op: 1, halo: true }, key: { w: 2.2, op: .95 }, ref: { w: 1.5, op: .6, color: "#8b96a8", dash: "2 4" } };
const TIER_RANK = { ref: 0, key: 1, main: 2 };
const HALO = "var(--card-background-color, #121a28)";
const tier = sr => {
  const t = TIERS[sr.tier || "key"];
  return { w: sr.width || t.w, op: t.op, halo: t.halo, color: sr.color || t.color || "currentColor", dash: sr.dash !== undefined ? sr.dash : t.dash };
};

const CSS = `
.rc { color: var(--primary-text-color, #e6edf7); font-size: 16px; padding: 0 12px 12px; box-sizing: border-box; }
.rc *, .rc-modal * { box-sizing: border-box; }
.rc button, .rc-modal button { min-height: 44px; min-width: 44px; padding: 0 14px; font: inherit; color: inherit; cursor: pointer;
  background: var(--secondary-background-color, #263146); border: 1px solid var(--divider-color, #ffffff24); border-radius: 10px;
  touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
.rc button.on, .rc-modal button.on { background: var(--primary-color, #03a9f4); border-color: transparent; color: #fff; }
.rc button:disabled, .rc-modal button:disabled { opacity: .4; }
.rc-seg { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 12px; }
.rc-seg button { flex: 1 1 0; }
.rc-seg.rc-chips { margin: 2px 0 8px; }
.rc-seg.rc-chips button { flex: 0 0 auto; font-size: .8em; padding: 3px 10px; }
.rc-main { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
.rc-map { flex: 1 1 340px; min-width: 0; }
.rc-map svg { display: block; width: 100%; height: auto; max-height: 72vh; margin: 0 auto; touch-action: manipulation; }
.rc-panel { flex: 1 1 320px; min-width: 0; }
.rc-maps { flex: 1 1 100%; display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start; }
.rc-maps .rc-map { flex: 1 1 260px; }
.rc-all .rc-panel { flex: 1 1 100%; }
.rc-bal-row { padding: 10px 0; border-top: 1px solid var(--divider-color, #ffffff24); }
.rc-bal-row:first-child { border-top: 0; }
.rc-bal-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.rc-bal-head b { font-size: 1.02em; }
.rc-bal-row input[type=range] { width: 100%; margin: 8px 0 6px; accent-color: var(--primary-color, #03a9f4); height: 28px; }
.rc-barbox { position: relative; height: 12px; border-radius: 6px; background: #ffffff14; }
.rc-barbox > i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; transition: width .2s; }
.rc-barbox > u { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #fff; opacity: .85; text-decoration: none; }
.rc-bal-sum { display: flex; justify-content: space-between; align-items: baseline; padding: 8px 0 2px; font-size: 1.1em; }
.rc-dial { width: 100%; max-width: 340px; display: block; margin: 0 auto; touch-action: none; user-select: none; -webkit-user-select: none; }
.rc-dkey { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin: 2px 0 6px; }
.rc-dkey .rc-step { background: #ffffff0d; border-radius: 12px; padding: 2px 4px; }
.rc-dkey .rc-step span { min-width: 3.4em; text-align: center; }
.rc-all .rc-map svg { max-height: 60vh; }
.rc-panel h3 { margin: 0 0 4px; font-size: 1.3em; }
.rc-sub { color: var(--secondary-text-color, #9aa7b8); margin: 0 0 12px; }
.rc-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 10px 0; flex-wrap: wrap; }
.rc-row > label, .rc-row > .rc-lbl { flex: 1 1 120px; }
.rc-step { display: flex; align-items: center; gap: 4px; }
.rc-step span { min-width: 4.2em; text-align: center; font-size: 1.25em; font-variant-numeric: tabular-nums; }
.rc-chips { display: flex; gap: 6px; flex-wrap: wrap; }
.rc-sect { border-top: 1px solid var(--divider-color, #ffffff24); margin-top: 12px; padding-top: 4px; }
.rc-sect h4 { margin: 10px 0 0; font-size: .9em; text-transform: uppercase; letter-spacing: .06em; color: var(--secondary-text-color, #9aa7b8); }
.rc-modal { position: fixed; inset: 0; z-index: 9999; display: flex; align-items: center; justify-content: center;
  background: rgba(0, 0, 0, .65); color: var(--primary-text-color, #e6edf7); font-family: system-ui, sans-serif; font-size: 16px; }
.rc-sheet { background: var(--card-background-color, #121a28); width: min(760px, 100%); max-height: 100%; display: flex; flex-direction: column;
  border-radius: 16px; overflow: hidden; padding-bottom: env(safe-area-inset-bottom); }
.rc-sheet header { display: flex; align-items: center; justify-content: space-between; padding: 12px 16px; gap: 12px;
  border-bottom: 1px solid var(--divider-color, #ffffff24); }
.rc-sheet header h3 { margin: 0; font-size: 1.15em; }
.rc-body { padding: 12px 16px; overflow: auto; }
.rc-sheet footer { display: flex; gap: 10px; padding: 12px 16px; border-top: 1px solid var(--divider-color, #ffffff24); }
.rc-sheet footer button { flex: 1; }
.rc-chart { width: 100%; height: auto; display: block; overflow: visible; touch-action: none; user-select: none; -webkit-user-select: none; }
.rc-units { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: 8px; margin: 8px 0 4px; }
.rc-tile { border-radius: 12px; padding: 8px 10px; background: #ffffff0d; border-top: 3px solid #667085; min-width: 0; }
.rc-tile.heat { border-color: #ff7a45; background: #ff7a4514; } .rc-tile.cool { border-color: #3fa9ff; background: #3fa9ff14; }
.rc-tile .nm { font-size: .8em; color: var(--secondary-text-color, #9aa7b8); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rc-tile .big { font-size: 1.35em; font-weight: 700; line-height: 1.3; } .rc-tile.heat .big { color: #ff8a5c; } .rc-tile.cool .big { color: #5db3ff; }
.rc-tile .big small { font-size: .55em; font-weight: 400; color: var(--secondary-text-color, #9aa7b8); }
.rc-ctl { display: inline-block; font-size: .68em; font-weight: 600; letter-spacing: .03em; padding: 2px 7px; border-radius: 99px; margin: 4px 0 2px;
  background: #ffd16622; color: #ffd166; } .rc-ctl.rc { background: #3de0a522; color: #3de0a5; } .rc-ctl.md { background: #b48cff22; color: #b48cff; }
.rc-tbl { width: 100%; border-collapse: collapse; font-size: .82em; margin-top: 6px; }
.rc-tbl th, .rc-tbl td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--divider-color, #ffffff1a); white-space: nowrap; }
.rc-tbl th { color: var(--secondary-text-color, #9aa7b8); font-weight: 500; }
.rc-tbl td.ok { color: #3de0a5; } .rc-tbl td.warn { color: #ffd166; } .rc-tbl td.bad { color: #ff7a45; }
.rc-tbl small { color: var(--secondary-text-color, #9aa7b8); }
.rc-badge { display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: .8em; font-weight: 600; }
.rc-badge.ok { background: #3de0a522; color: #3de0a5; } .rc-badge.warn { background: #ffd16622; color: #ffd166; }
.rc-tile button.rc-hand { width: 100%; min-height: 36px; margin-top: 6px; font-size: .75em; padding: 0 6px; }
.rc-tile .why { font-size: .72em; color: var(--secondary-text-color, #9aa7b8); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 4px; }
.rc-g { position: relative; height: 8px; border-radius: 4px; background: #ffffff14; margin-top: 6px; }
.rc-g .band { position: absolute; top: 0; bottom: 0; left: 50%; transform: translateX(-50%); background: #3de0a533; border-radius: 4px; }
.rc-g .tick { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 2px; margin-left: -1px; background: #ffffff55; }
.rc-g i { position: absolute; top: 50%; width: 12px; height: 12px; margin: -6px 0 0 -6px; border-radius: 50%; background: #98a2b3; border: 2px solid #0d131d; }
.rc-g i.hot { background: #ff8a5c; } .rc-g i.cold { background: #5db3ff; } .rc-g i.ok { background: #3de0a5; }
.rc-rows { margin-top: 4px; }
.rc-rm { display: grid; grid-template-columns: minmax(0, 36%) 1fr 3.4em; align-items: center; gap: 10px; width: 100%; min-height: 40px; margin: 2px 0; padding: 0 8px; text-align: left; }
.rc-rm .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .95em; }
.rc-rm .nm .star { color: #ffd166; margin-left: 4px; }
.rc-pips { display: inline-flex; gap: 2px; margin-left: 6px; vertical-align: middle; }
.rc-pips b { width: 5px; height: 5px; border-radius: 50%; background: #ffffff2e; } .rc-pips b.on { background: var(--primary-color, #03a9f4); }
.rc-rm .t { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.rc-pr { display: flex; align-items: center; justify-content: space-between; gap: 10px; width: 100%; min-height: 44px; margin: 4px 0; padding: 0 12px; text-align: left; }
.rc-pr .nm { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rc-pr .nm .star { color: #ffd166; margin-left: 4px; }
.rc-pr .rc-d { font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.rc-pr .rc-d small { font-weight: 400; color: var(--secondary-text-color, #9aa7b8); }
.rc-chips2 { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.rc-chips2 button { min-height: 36px; padding: 0 10px; font-size: .9em; }
.rc-chips2 b { margin-left: 6px; color: #5db3ff; }
.rc-legend { display: flex; justify-content: space-between; font-size: .7em; color: var(--secondary-text-color, #9aa7b8); padding: 0 8px; margin-top: 2px; }
.rc-pills { display: flex; gap: 8px; overflow-x: auto; padding: 10px 2px 4px; scroll-snap-type: x proximity; -webkit-overflow-scrolling: touch; }
.rc-pill { flex: 0 0 auto; scroll-snap-align: center; min-height: 44px; padding: 0 14px; border-radius: 22px; display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
.rc-pill i { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.rc-ctl2 { margin-top: 4px; }
.rc-nav { display: flex; align-items: center; gap: 8px; }
.rc-nav button { flex: 0 0 52px; min-height: 56px; font-size: 1.9em; line-height: 1; padding: 0; }
.rc-navt { flex: 1 1 auto; min-width: 0; text-align: center; display: flex; flex-direction: column; gap: 2px; }
.rc-navt b { font-size: 1.15em; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rc-navt small { color: var(--secondary-text-color, #9aa7b8); }
.rc-big { display: grid; gap: 8px; margin-top: 10px; }
.rc-big button { min-height: 64px; font-size: 1.05em; font-weight: 600; border-radius: 12px; }
.rc-mid { min-height: 48px; padding: 0 16px; }
.rc-in { min-height: 48px; border-radius: 10px; border: 1px solid var(--divider-color, #ffffff30); background: transparent; color: inherit; padding: 0 12px; font: inherit; }
.rc-banner { display: flex; align-items: center; justify-content: space-between; gap: 10px; background: #ffd16622; color: #ffd166; border-radius: 12px; padding: 8px 8px 8px 14px; margin-bottom: 8px; font-weight: 600; }
.rc-banner button { min-height: 44px; }
@media (max-width: 600px) {
  .rc-modal { align-items: flex-end; }
  .rc-sheet { border-radius: 16px 16px 0 0; height: 100%; max-height: 100%; }
}
`;

const isOurs = c => c === "room_climate" || c === "model";  // Room Climate drives the unit (directly or through the planner)
const planLabel = l => !l ? "—" : l === "sleep" ? "off" : l === "off" ? "idle" : l.startsWith("sp@") ? (l.slice(3) === "+0" ? "target" : `${l.slice(3)}°`)
  : l.startsWith("run") ? `run ${l.split("@")[1] || ""}` : l;  // a planner option, in words
const FLOOR_NAMES = { 1: "Basement", 2: "First Floor", 3: "Second Floor" };

class RoomMapCard extends HTMLElement {
  get _admin() { return !!(this._config && this._config.admin); }
  setConfig(config) {
    // Opens on the First Floor (floor 2); card config `default_floor` overrides.
    this._config = config; this._sel = null; this._floor = config.default_floor || 2; this._data = null;
    try { this._build(); } catch (e) { this._fail("setConfig", e); }
  }
  set hass(hass) {
    this._hass = hass;
    const ov = this._config && this._config.overlays;
    if (ov && ov.length && this._data && !this._modal && !this._ovPlace && this._config.page !== "openings") {
      const sig = ov.map(o => (hass.states[o.entity] || {}).state).join("|");
      if (sig !== this._ovSig) { this._ovSig = sig; this._render(); }
    }
    if (!this._data && !this._loading) this._refresh();
    const now = Date.now();
    if (!this._last || now - this._last > 15000) { this._last = now; this._refresh(); }
  }
  getCardSize() { return 8; }
  disconnectedCallback() { this._closeSchedule(); }

  async _refresh() {
    this._loading = true;
    try {
      this._data = await this._hass.callWS({ type: "room_climate/get" });
      this._failed = null;
      if (!this._modal && !this._opEditing) this._render();  // don't rebuild the page under an open editor (or a field being typed in)
      else if (this._diag) this._diagUpdate();  // diagnostics stay live
      else if (this._unitOpen) this._unitUpdate();
      else if (this._roomPop) this._roomLive();  // the room pop-up stays live without being rebuilt (that closed the history section)
    } catch (e) { this._fail("refresh", e); }
    finally { this._loading = false; }
  }
  async _set(patch) {
    try {
      this._data = await this._hass.callWS({ type: "room_climate/set_room", room_id: this._sel, ...patch });
      this._render();
    } catch (e) { this._fail("set_room", e); }
  }
  async _setControl(unitId, control) {
    try {
      this._data = await this._hass.callWS({ type: "room_climate/set_control", unit_id: unitId, control });
      this._render(); this._diagUpdate();
    } catch (e) { this._fail("set_control", e); }
  }
  // Experiment day: run the units in a planned sequence for `hours` (0 = stop) so the model learns more.
  async _experiment(hours) {
    if (hours && !confirm(`Run an experiment for ${hours} hours?\n\nThe units take turns running on their own (and off) so the model can learn ` +
      `how each one affects every room. Rooms may drift a few degrees from their targets. The last hour is normal control, ` +
      `so the house is back on schedule when the time is up.`)) return;
    try {
      this._data = await this._hass.callWS(hours ? { type: "room_climate/experiment_start", hours } : { type: "room_climate/experiment_stop" });
      this._render();
    } catch (e) { this._fail("experiment", e); }
  }
  // Show the problem in the card (instead of a blank page) and send it to the HA log so it can be diagnosed remotely.
  _fail(where, e) {
    const msg = `${where}: ${(e && e.message) || (e && e.code) || JSON.stringify(e) || e}`;
    console.error("[room-map-card]", msg, e);
    if (this._failed !== msg) {  // report each distinct failure once, not on every 15s retry
      this._failed = msg;
      try { this._hass.callWS({ type: "room_climate/log_client", message: msg, stack: String((e && e.stack) || "").slice(0, 1500), ua: navigator.userAgent, where: location.pathname }).catch(() => {}); } catch (_) { /* hass not ready */ }
    }
    if (this._wrap && !this._data) this._wrap.innerHTML = `<div style="padding:16px;color:#ff8a5c;font-family:monospace;font-size:13px;white-space:pre-wrap">Room Climate could not load\n${msg.replace(/[<&]/g, "")}\nRetrying every 15 s.</div>`;
  }
  // Card config `floor_names: {1: "...", ...}` overrides these.
  _floorName(f) {
    return ((this._config || {}).floor_names || {})[f] || FLOOR_NAMES[f] || `Floor ${f}`;
  }
  _color(t, target) {
    if (t == null) return "#888";
    const d = t - target;
    return d < -1 ? "#4a90d9" : d > 1 ? "#e0763a" : "#4caf7d";
  }
  _build() {
    // Styles are inlined: HA renders cards inside shadow DOM, where <head> stylesheets don't apply.
    this.innerHTML = `<style>${CSS}</style><ha-card header="Room climate"><div class="rc"></div></ha-card>`;
    this._wrap = this.querySelector(".rc");
    this._wrap.addEventListener("click", e => this._click(e));
    this._wrap.addEventListener("change", e => this._opChange(e));
    this._wrap.addEventListener("toggle", e => { if (e.target.dataset && e.target.dataset.adv) this._advOpen = e.target.open; }, true);
    this._wrap.addEventListener("focusin", e => { if (e.target.matches && e.target.matches("input,select")) this._opEditing = true; });
    this._wrap.addEventListener("focusout", () => { this._opEditing = false; });
  }

  _click(e) {
    if (this._config.page === "openings") { this._opClick(e); return; }
    // overlays: placing one (admin), or tapping a button overlay (opens that entity's more-info dialog)
    if (this._ovPlace && e.target.closest("svg[data-map]") && !e.target.closest("[data-act]")) {
      const svg = e.target.closest("svg[data-map]"), pt = svg.createSVGPoint();
      pt.x = e.clientX; pt.y = e.clientY;
      const q = pt.matrixTransform(svg.getScreenCTM().inverse()), ent = this._ovPlace; this._ovPlace = null;
      this._hass.callWS({ type: "room_climate/overlay_place", entity: ent, floor: +svg.dataset.fl, x: +q.x.toFixed(1), y: +q.y.toFixed(1) })
        .then(r => { this._data = r; this._render(); }).catch(err => this._fail("overlay_place", err));
      return;
    }
    const ovt = e.target.closest("[data-ov]");
    if (ovt) { this.dispatchEvent(new CustomEvent("hass-more-info", { bubbles: true, composed: true, detail: { entityId: ovt.dataset.ov } })); return; }
    const opm = e.target.closest("[data-opmk]");
    if (opm) { this._mainOp = opm.dataset.opmk; this._sel = null; this._panel(); this._render(); return; }
    const ops = e.target.closest("[data-opset]");
    if (ops && this._data) {
      const o = (this._data.openings || []).find(x => x.id === ops.dataset.opset);
      if (o) { const { changed, ...rest } = o; this._hass.callWS({ type: "room_climate/opening_save", item: { ...rest, state: ops.dataset.st } }).then(r => { this._data = r; this._render(); }).catch(err => this._fail("opening_save", err)); }
      return;
    }
    const ut = e.target.closest("[data-unit]");
    if (ut && this._admin) { this._openUnit(ut.dataset.unit); return; }
    const t = e.target.closest("[data-act],[data-room],[data-floor]");
    if (!t || !this._data) return;
    if (["diag", "model", "balance", "ctl", "exp-start", "exp-stop"].includes(t.dataset.act) && !this._admin) return;  // admin view only
    if (t.dataset.act === "toggle-ops") { this._showOpenings = !this._showOpenings; if (!this._showOpenings) this._mainOp = null; this._render(); return; }
    if (t.dataset.act === "close-room") { this._sel = null; this._render(); return; }
    if (t.dataset.act === "op-close") { this._mainOp = null; this._render(); return; }
    if (t.dataset.act === "ov-place" && this._admin) { this._ovPlace = this._ovPlace === t.dataset.e ? null : t.dataset.e; this._render(); return; }
    if (t.dataset.act === "ov-cancel") { this._ovPlace = null; this._render(); return; }
    if (t.dataset.act === "diag") { this._openDiag(); return; }
    if (t.dataset.act === "balance") { this._openBalance(); return; }
    if (t.dataset.act === "model") { this._openModel(); return; }
    if (t.dataset.act === "ctl") { this._setControl(t.dataset.u, t.dataset.c); return; }
    if (t.dataset.act === "exp-start") { this._experiment(+t.dataset.h); return; }
    if (t.dataset.act === "exp-stop") { this._experiment(0); return; }
    if (t.dataset.act === "note-add" && this._admin) {
      const inp = this._wrap.querySelector("input[data-note]"), text = inp && inp.value.trim();
      if (text) this._hass.callWS({ type: "room_climate/note_add", text }).then(r => { this._data = r; this._render(); }).catch(e => this._fail("note_add", e));
      return;
    }
    if (t.dataset.act === "note-del" && this._admin) {
      this._hass.callWS({ type: "room_climate/note_remove", id: t.dataset.id }).then(r => { this._data = r; this._render(); }).catch(e => this._fail("note_remove", e));
      return;
    }
    const room = this._data.rooms.find(r => r.id === this._sel);
    const live = room ? this._data.live[room.id] || {} : {};
    if (t.dataset.floor) { this._floor = +t.dataset.floor; this._sel = null; this._render(); return; }
    if (t.dataset.room) {
      this._sel = t.dataset.room; this._holdTemp = null;
      const r = this._data.rooms.find(x => x.id === this._sel); if (r) this._floor = r.floor || 1;  // overview rows can be on another floor
      this._render(); return;
    }
    const d = +t.dataset.d;
    switch (t.dataset.act) {
      case "def": this._set({ default_temp: room.default_temp + d }); break;
      case "dial-t": { const P = this._pending(room, live); P.t = clamp(Math.round(P.t) + d, TEMP_MIN, TEMP_MAX); this._dialRefresh(room); break; }
      case "dial-w": { const P = this._pending(room, live); P.w = clamp(P.w + d, 0, LADDER.length - 1); this._dialRefresh(room); break; }
      case "dhold": {
        const P = this._pending(room, live), dT = Math.abs(P.t - live.target) > 0.01, dW = P.w !== nearestRung(live.priority ?? room.priority);
        const body = { hold_hours: +t.dataset.h };
        if (dT || room.hold_temp != null) body.hold_temp = dT ? P.t : room.hold_temp;
        if (dW || room.hold_priority != null) body.hold_priority = dW ? LADDER[P.w] : room.hold_priority;
        this._pend = null; this._set(body); break;
      }
      case "dclear": this._pend = null; this._set({ hold_temp: null, hold_priority: null, hold_hours: null }); break;
      case "hold-step": this._holdTemp = (this._holdTemp ?? room.hold_temp ?? live.target) + d; this._panel(); break;
      case "rpred": this._rhPred = t.dataset.v; this._panel(); break;
      case "rh": this._rhHours = +t.dataset.h; this._roomHist(room.id, true); this._panel(); break;
      case "prio": this._set({ priority: +t.dataset.v }); break;
      case "hold": this._set({ hold_temp: this._holdTemp ?? room.hold_temp ?? live.target, hold_hours: +t.dataset.h }); break;
      case "hold-clear": this._set({ hold_temp: null, hold_hours: null }); break;
      case "sched": this._openSchedule(room); break;
      case "psched": this._openSchedule(room, "prio"); break;
    }
  }

  _render() {
    const d = this._data; if (!d) return;
    if (this._config.page === "openings") { this._renderOpenings(); return; }
    const floors = [...new Set(d.rooms.map(r => r.floor || 1))].sort();
    if (!floors.includes(this._floor)) this._floor = floors[0];
    const all = this._config.floors === "all" && floors.length > 1;  // every floor side by side, no tabs
    const ovs = this._config.overlays || [];
    const pos = d.overlay_pos || {};
    const where = o => pos[o.entity] || (o.x != null ? { floor: o.floor, x: o.x, y: o.y } : null);
    // side-by-side order: config `floor_order` (e.g. [2, 3, 1]: first floor, second floor, basement last); floors not listed follow
    const order = all ? [...(this._config.floor_order || []).filter(f => floors.includes(f)), ...floors.filter(f => !(this._config.floor_order || []).includes(f))] : [this._floor];
    const svgs = order.map(f => this._floorSvg(f, ovs, where));
    const tabs = !all && floors.length > 1 ? `<div class="rc-seg">${floors.map(f =>
      `<button data-floor="${f}" class="${f === this._floor ? "on" : ""}">${this._floorName(f)}</button>`).join("")}</div>` : "";
    const chips = [];
    if ((d.openings || []).length) chips.push(`<button data-act="toggle-ops" class="${this._showOpenings ? "on" : ""}">Doors &amp; registers</button>`);
    if (this._admin) for (const o of ovs) chips.push(`<button data-act="ov-place" data-e="${o.entity}" class="${this._ovPlace === o.entity ? "on" : ""}">${where(o) ? "Move" : "Place"}: ${(o.label || o.entity).replace(/[<&]/g, "")}</button>`);
    const bar = chips.length ? `<div class="rc-chips" style="margin:0 0 8px">${chips.join("")}</div>` : "";
    const hint = this._ovPlace ? `<div class="rc-banner">Tap the plan where ${(((ovs.find(o => o.entity === this._ovPlace)) || {}).label || this._ovPlace).replace(/[<&]/g, "")} goes<button data-act="ov-cancel">Cancel</button></div>` : "";
    const maps = all
      ? `<div class="rc-maps">${svgs.map((m, i) => `<div class="rc-map"><div class="rc-sub" style="margin:0 0 4px;text-align:center">${this._floorName(order[i])}</div>${m}</div>`).join("")}</div>`
      : `<div class="rc-map">${svgs[0]}</div>`;
    this._wrap.innerHTML = `${tabs}${bar}${hint}<div class="rc-main${all ? " rc-all" : ""}">${maps}<div class="rc-panel"></div></div>`;
    this._panel();
  }

  // One floor's plan as an <svg> string: rooms, optional openings, unit markers (admin) and the overlays placed on this floor.
  _floorSvg(F, ovs, where) {
    const d = this._data;
    const rooms = d.rooms.filter(r => (r.floor || 1) === F);
    let view = (this._config.floor_views || {})[F];
    const [iw, ih] = this._config.image_size || [100, 100];
    if (!view && this._config.theme === "tech") view = this._fit(rooms);  // no geometry needed in the card config
    const vb = view ? [view.x, view.y, view.w, view.h] : [0, 0, 100, 100];
    const k = vb[2] / 100;  // 1 on the legacy 0-100 grid; scales text/strokes on a pixel-space crop
    const tech = this._config.theme === "tech";
    const ink = tech ? "#cfe8ff" : "currentColor";
    const bg = tech
      ? `<defs>
           <pattern id="rc-grid" width="${10 * k}" height="${10 * k}" patternUnits="userSpaceOnUse">
             <path d="M${10 * k} 0H0V${10 * k}" fill="none" stroke="#3fa9ff" stroke-opacity=".09" stroke-width="${.25 * k}"/></pattern>
           <filter id="rc-glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="${.9 * k}" result="b"/>
             <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
         </defs>
         <rect x="${vb[0]}" y="${vb[1]}" width="${vb[2]}" height="${vb[3]}" fill="#0a111d"/>
         <rect x="${vb[0]}" y="${vb[1]}" width="${vb[2]}" height="${vb[3]}" fill="url(#rc-grid)"/>`
      : this._config.floorplan
        ? `<image href="${this._config.floorplan}" width="${iw}" height="${view ? ih : 100}" preserveAspectRatio="xMidYMid meet"/>`
        : `<rect width="100" height="100" fill="none" stroke="currentColor" stroke-opacity=".2"/>`;
    const palette = { hot: "#ff7a45", cold: "#3fa9ff", none: "#667085" };
    // tech theme: green = controllable (drives a unit), blue = monitor-only
    const GREEN = "#3de0a5", BLUE = "#3fa9ff";
    const shapes = rooms.map(r => {
      const live = d.live[r.id] || {}, s = r.shape || {};
      const sel = r.id === this._sel;
      const ctl = !!r.unit;
      const col = tech ? (live.temp == null ? palette.none : ctl ? GREEN : BLUE) : this._color(live.temp, live.target);
      const active = tech && isOurs(((d.units_live || {})[r.unit] || {}).control) && (live.mode === "heat" || live.mode === "cool");
      const cx = s.x + s.w / 2, cy = s.y + s.h / 2;
      const txt = live.temp == null ? "no sensor" : live.temp.toFixed(1) + "°";
      if (!tech) return `<g data-room="${r.id}" style="cursor:pointer">
        <rect x="${s.x}" y="${s.y}" width="${s.w}" height="${s.h}" rx="${1.5 * k}" fill="${col}"
              fill-opacity=".35" stroke="${sel ? "var(--primary-color)" : "currentColor"}" stroke-width="${(sel ? 1 : .3) * k}"/>
        <text x="${cx}" y="${cy - k}" text-anchor="middle" font-size="${4 * k}" fill="currentColor">${r.name}</text>
        <text x="${cx}" y="${cy + 5 * k}" text-anchor="middle" font-size="${3.5 * k}" fill="currentColor">
          ${live.temp == null ? "no sensor" : live.temp.toFixed(1) + "° → " + live.target + "°"}</text></g>`;
      const small = Math.min(s.w, s.h) < 20 * k;
      return `<g data-room="${r.id}" style="cursor:pointer" filter="${sel ? "url(#rc-glow)" : ""}">
        <rect x="${s.x}" y="${s.y}" width="${s.w}" height="${s.h}" rx="${1 * k}" fill="${col}" fill-opacity="${sel ? .22 : .1}"
              stroke="${col}" stroke-width="${(sel ? 1.1 : .6) * k}" ${sel ? `stroke-dasharray="${3 * k} ${1.5 * k}"><animate attributeName="stroke-dashoffset" from="0" to="${-9 * k}" dur="1.2s" repeatCount="indefinite"/></rect>` : "/>"}
        <path d="M${s.x} ${s.y + 4 * k}V${s.y}H${s.x + 4 * k}M${s.x + s.w - 4 * k} ${s.y + s.h}H${s.x + s.w}V${s.y + s.h - 4 * k}" fill="none" stroke="${col}" stroke-width="${1.2 * k}"/>
        ${active ? `<circle cx="${s.x + s.w - 3 * k}" cy="${s.y + 3 * k}" r="${1.2 * k}" fill="${live.mode === "heat" ? palette.hot : palette.cold}"><animate attributeName="opacity" values="1;.2;1" dur="1.4s" repeatCount="indefinite"/></circle>` : ""}
        <text x="${cx}" y="${cy - (small ? 1 : 2) * k}" text-anchor="middle" font-size="${(small ? 2.6 : 3.2) * k}" fill="${ink}" fill-opacity=".75" letter-spacing="${.3 * k}">${r.name.toUpperCase()}</text>
        <text x="${cx}" y="${cy + (small ? 3.5 : 5.5) * k}" text-anchor="middle" font-size="${(small ? 4 : 6) * k}" font-weight="600" fill="${col}">${txt}</text>
        ${small ? "" : `<text x="${cx}" y="${cy + 10 * k}" text-anchor="middle" font-size="${2.6 * k}" fill="${ink}" fill-opacity=".55">${ctl ? "TARGET " + live.target + "°" : "MONITOR ONLY"}${live.rh != null ? " · " + Math.round(live.rh) + "% RH" : ""}</text>`}</g>`;
    }).join("");
    const unitMarks = !this._admin ? "" : (d.unit_markers || []).filter(m => m.floor === F).map(m => {
      const ud = (d.units || []).find(x => x.id === m.unit) || {}, live = (d.units_live || {})[m.unit] || {};
      const c = live.mode === "heat" ? palette.hot : live.mode === "cool" ? palette.cold : "#3de0a5", w = Math.max(m.w, 12), h = Math.max(m.h, 12);
      return `<g data-unit="${m.unit}" style="cursor:pointer"><circle cx="${m.x}" cy="${m.y}" r="${Math.max(w, h) * 0.9}" fill="#000" fill-opacity="0.001"/>
        <rect x="${m.x - w * 0.7}" y="${m.y - h * 0.7}" width="${w * 1.4}" height="${h * 1.4}" rx="${2 * k}" fill="${c}" fill-opacity=".22" stroke="${c}" stroke-width="${1.1 * k}"/>
        <path d="M${m.x - w * 0.4} ${m.y - h * 0.15}H${m.x + w * 0.4}M${m.x - w * 0.4} ${m.y + h * 0.12}H${m.x + w * 0.4}M${m.x - w * 0.4} ${m.y + h * 0.4}H${m.x + w * 0.4}" stroke="${c}" stroke-width="${.8 * k}"/>
        <title>${ud.name || m.unit}</title></g>`; }).join("");
    const rot = { up: 0, right: 90, down: 180, left: 270 }[this._config.north];
    const compass = rot == null ? "" : `<g transform="translate(${vb[0] + vb[2] - 8 * k} ${vb[1] + 8 * k}) rotate(${rot})" fill="${ink}" opacity=".7">
        <path d="M0 -6 L2.5 2 L0 0.5 L-2.5 2 Z" transform="scale(${k})"/>
        <text y="${-7 * k}" text-anchor="middle" font-size="${3.5 * k}" transform="rotate(${-rot} 0 ${-7 * k})">N</text></g>`;
    return `<svg viewBox="${vb.join(" ")}" data-map="1" data-fl="${F}" style="${tech ? "border-radius:10px;" : ""}${this._ovPlace ? "cursor:crosshair" : ""}">${bg}${shapes}${this._showOpenings ? this._openingMarks(k, F) : ""}${unitMarks}${this._overlayMarks(ovs, where, k, F)}${compass}</svg>`;
  }

  // Overlays from the card config: read-only markers for other entities, drawn where the owner placed them. kind "contact" (a door
  // contact: open / closed) or "button" (e.g. the alarm panel: tap opens its keypad in HA's more-info dialog).
  _overlayMarks(ovs, where, k, F) {
    const st = (this._hass || {}).states || {};
    return ovs.map(o => {
      const p = where(o);
      if (!p || p.floor !== F) return "";
      const s = (st[o.entity] || {}).state, z = k;
      const label = String(o.label || o.entity).replace(/[<&"]/g, "");
      if (o.kind === "button") {
        const c = s === "triggered" ? "#ff4d4f" : s === "arming" || s === "pending" ? "#ffd166" : /^armed/.test(s || "") ? "#5db3ff" : s === "disarmed" ? "#3de0a5" : "#8a94a6";
        const armed = /^armed|^arming|^pending|^triggered/.test(s || "");
        const pulse = s === "triggered" ? `<animate attributeName="opacity" values="1;.35;1" dur="0.9s" repeatCount="indefinite"/>` : "";
        return `<g data-ov="${o.entity}" style="cursor:pointer"><title>${label}: ${s || "unknown"}</title><circle cx="${p.x}" cy="${p.y}" r="${8 * z}" fill="#000" fill-opacity="0.001"/>
          <circle cx="${p.x}" cy="${p.y}" r="${5.4 * z}" fill="${c}" fill-opacity=".2" stroke="${c}" stroke-width="${1.1 * z}">${pulse}</circle>
          <rect x="${p.x - 2.6 * z}" y="${p.y - 0.2 * z}" width="${5.2 * z}" height="${3.6 * z}" rx="${.6 * z}" fill="${c}"/>
          <path d="M${p.x - 1.7 * z} ${p.y - 0.2 * z}V${p.y - 1.8 * z}a${1.7 * z} ${1.7 * z} 0 0 1 ${3.4 * z} 0${armed ? `V${p.y - 0.2 * z}` : `V${p.y - 1.2 * z}`}" fill="none" stroke="${c}" stroke-width="${.9 * z}" stroke-linecap="round"/></g>`;
      }
      const open = s === "on", gone = !s || s === "unavailable" || s === "unknown";
      const c = gone ? "#8a94a6" : open ? "#ff8a5c" : "#3de0a5";
      const leaf = open ? `<line x1="${p.x - 2 * z}" y1="${p.y + 3.4 * z}" x2="${p.x - 2 * z + 4.6 * z * Math.cos(1.2)}" y2="${p.y + 3.4 * z - 4.6 * z * Math.sin(1.2)}" stroke="${c}" stroke-width="${1.2 * z}" stroke-linecap="round"/>`
        : `<line x1="${p.x - 2.6 * z}" y1="${p.y + 3.4 * z}" x2="${p.x + 2.6 * z}" y2="${p.y + 3.4 * z}" stroke="${c}" stroke-width="${1.4 * z}" stroke-linecap="round"/>`;
      return `<g><title>${label}: ${gone ? "no reading" : open ? "open" : "closed"}</title><circle cx="${p.x}" cy="${p.y}" r="${4.8 * z}" fill="${c}" fill-opacity=".14" stroke="${c}" stroke-width="${.6 * z}"/>${leaf}</g>`;
    }).join("");
  }

  // The registers and doors from the Openings data on the main plan (the "Doors & registers" toggle): same colours as that page, tap to set.
  _openingMarks(k, F) {
    const d = this._data, LV = { register: { closed: 0, partial: .5, open: 1 }, door: { closed: 0, cracked: .15, open: .6, wide: 1 } };
    const col = l => l == null ? "#8a94a6" : l < .1 ? "#ff7a45" : l < .8 ? "#ffd166" : "#3de0a5";
    return (d.openings || []).filter(o => o.floor === F).map(o => {
      const l = LV[o.kind][o.state], c = col(l), z = k, on = this._mainOp === o.id;
      const ring = on ? `<circle cx="${o.x}" cy="${o.y}" r="${6 * z}" fill="none" stroke="#fff" stroke-width="${.7 * z}"/>` : "";
      const icon = o.kind === "register"
        ? `<rect x="${o.x - 2.4 * z}" y="${o.y - 2.4 * z}" width="${4.8 * z}" height="${4.8 * z}" rx="${.6 * z}" fill="${c}" fill-opacity=".25" stroke="${c}" stroke-width="${.7 * z}"/>`
        : `<line x1="${o.x}" y1="${o.y}" x2="${o.x + 5 * z * Math.cos((l == null ? .5 : l) * 1.4)}" y2="${o.y - 5 * z * Math.sin((l == null ? .5 : l) * 1.4)}" stroke="${c}" stroke-width="${1.3 * z}" stroke-linecap="round"/><circle cx="${o.x}" cy="${o.y}" r="${.9 * z}" fill="${c}"/>`;
      return `<g data-opmk="${o.id}" style="cursor:pointer"><circle cx="${o.x}" cy="${o.y}" r="${6.5 * z}" fill="#000" fill-opacity="0.001"/>${ring}${icon}</g>`;
    }).join("");
  }

  // The small editor for a register or door picked on the main plan.
  _mainOpHtml() {
    const o = (this._data.openings || []).find(x => x.id === this._mainOp);
    if (!o) return "";
    const LBL = { register: { closed: "Closed", partial: "Half open", open: "Fully open" }, door: { closed: "Closed", cracked: "Cracked", open: "Open", wide: "Wide open" } };
    const btns = Object.keys(LBL[o.kind]).map(st => `<button data-opset="${o.id}" data-st="${st}" class="${o.state === st ? "on" : ""}" style="min-height:52px">${LBL[o.kind][st]}</button>`).join("");
    return `<div class="rc-sect" style="border:1px solid var(--divider-color,#ffffff30);border-radius:10px;padding:8px 10px;margin-bottom:10px"><h4>${o.kind === "register" ? "Register" : "Door"}: ${o.name.replace(/[<&]/g, "")}</h4>
      <div class="rc-seg" style="margin:6px 0">${btns}</div><button data-act="op-close" style="width:100%">Done</button></div>`;
  }

  // ---- Openings page (card config `page: openings`): the registers and doors, their positions and how open each one is ----
  _renderOpenings() {
    const d = this._data;
    const floors = [...new Set(d.rooms.map(r => r.floor || 1))].sort();
    if (!floors.includes(this._floor)) this._floor = floors[0];
    const rooms = d.rooms.filter(r => (r.floor || 1) === this._floor);
    const v = this._fit(rooms) || { x: 0, y: 0, w: 100, h: 100 }, vb = [v.x, v.y, v.w, v.h], k = vb[2] / 100;
    const all = d.openings || [];
    const items = all.filter(o => o.floor === this._floor).sort((a, b) => a.y - b.y || a.x - b.x);  // top to bottom: the order ‹ › steps through
    if (!items.some(o => o.id === this._opSel)) this._opSel = items.length ? items[0].id : null;
    const sel = items.find(o => o.id === this._opSel);
    const LV = { register: { closed: 0, partial: .5, open: 1 }, door: { closed: 0, cracked: .15, open: .6, wide: 1 } };
    const LBL = { register: { closed: "Closed", partial: "Half open", open: "Fully open" },
                  door: { closed: "Closed", cracked: "Cracked", open: "Open", wide: "Wide open" } };
    const col = l => l == null ? "#8a94a6" : l < .1 ? "#ff7a45" : l < .8 ? "#ffd166" : "#3de0a5";
    const lvl = o => LV[o.kind][o.state];
    const rec = d.openings_rec || {};
    const conf = d.openings_conf || {};
    const sure = o => conf[o.id] == null ? 1 : conf[o.id];  // how far its reported state is trusted
    const want = o => (rec[o.id] && !rec[o.id].match) ? rec[o.id] : null;  // a suggestion that differs from how it is set now
    const esc = t => String(t).replace(/[<&]/g, "");
    const roomName = id => (d.rooms.find(r => r.id === id) || {}).name || "";
    const short = o => o.name.replace(/ (register|door)\b/i, "").replace(/ · .*/, "");
    const roomSvg = rooms.map(r => { const s = r.shape || {};
      return `<g><rect x="${s.x}" y="${s.y}" width="${s.w}" height="${s.h}" rx="${k}" fill="#3fa9ff" fill-opacity=".07" stroke="#3fa9ff" stroke-opacity=".5" stroke-width="${.5 * k}"/>
        <text x="${s.x + s.w / 2}" y="${s.y + 4.5 * k}" text-anchor="middle" font-size="${3.2 * k}" fill="#cfe8ff" fill-opacity=".6" letter-spacing="${.3 * k}">${r.name.toUpperCase()}</text></g>`; }).join("");
    const marker = o => {
      const l0 = lvl(o), l = l0 == null ? .5 : l0, c = col(l0), on = o.id === this._opSel, z = 6.4 * k;
      const hit = `<circle cx="${o.x}" cy="${o.y}" r="${6.5 * k}" fill="#000" fill-opacity="0.001"/>`;  // a finger-sized target around the icon
      const ring = on ? `<circle cx="${o.x}" cy="${o.y}" r="${6 * k}" fill="none" stroke="#fff" stroke-width="${.8 * k}"><animate attributeName="r" values="${5.4 * k};${6.8 * k};${5.4 * k}" dur="1.6s" repeatCount="indefinite"/></circle>` : "";
      const w = want(o);
      const sug = w ? `<circle cx="${o.x}" cy="${o.y}" r="${8.2 * k}" fill="none" stroke="${col(LV[o.kind][w.rec])}" stroke-width="${1.1 * k}" stroke-dasharray="${2 * k} ${1.4 * k}"/>` : "";
      const lab = on ? `<text x="${o.x}" y="${o.y - 7.4 * k}" text-anchor="middle" font-size="${3.6 * k}" font-weight="700" fill="#fff" stroke="#0a111d" stroke-width="${.8 * k}" paint-order="stroke">${short(o)}</text>` : "";
      let icon;
      if (o.kind === "register") {
        const slats = [-1, 0, 1].map(i => `<line x1="${o.x - z / 2 + k}" x2="${o.x + z / 2 - k}" y1="${o.y + i * z / 3.2}" y2="${o.y + i * z / 3.2}" stroke="${c}" stroke-width="${(.5 + 1.1 * (1 - l)) * k}"/>`).join("");
        icon = `<rect x="${o.x - z / 2}" y="${o.y - z / 2}" width="${z}" height="${z}" rx="${.9 * k}" fill="${c}" fill-opacity="${.16 + .3 * (1 - l)}" stroke="${c}" stroke-width="${.9 * k}"/>${slats}`;
      } else {
        const a = (l * 80) * Math.PI / 180, L = 7.2 * k;  // a door leaf swung open by l*80 degrees from its closed position
        icon = `<circle cx="${o.x}" cy="${o.y}" r="${1.3 * k}" fill="${c}"/>
          <line x1="${o.x}" y1="${o.y}" x2="${o.x + L * Math.cos(a)}" y2="${o.y - L * Math.sin(a)}" stroke="${c}" stroke-width="${1.8 * k}" stroke-linecap="round"/>
          <path d="M${o.x + L} ${o.y}A${L} ${L} 0 0 0 ${o.x + L * Math.cos(a)} ${o.y - L * Math.sin(a)}" fill="none" stroke="${c}" stroke-opacity=".5" stroke-width="${.6 * k}" stroke-dasharray="${k} ${k}"/>`;
      }
      return `<g data-opsel="${o.id}" style="cursor:pointer">${hit}${sug}${ring}<g opacity="${(.38 + .62 * sure(o)).toFixed(2)}">${icon}</g>${lab}</g>`;
    };
    const pill = o => { const w = want(o);
      return `<button data-opsel="${o.id}" class="rc-pill ${o.id === this._opSel ? "on" : ""}"><i style="background:${col(lvl(o))};opacity:${(.4 + .6 * sure(o)).toFixed(2)}"></i>${short(o)}${sure(o) < .7 ? ` <small style="opacity:.6">?</small>` : ""}${w ? ` <em style="font-style:normal;color:${col(LV[o.kind][w.rec])}">→ ${LBL[o.kind][w.rec]}</em>` : ""}</button>`; };
    const states = o => Object.keys(LV[o.kind]);
    const big = o => `<div class="rc-big" style="grid-template-columns:repeat(${o.kind === "door" ? 2 : 3},1fr)">${states(o).map(st =>
      `<button data-opset="${o.id}" data-st="${st}" class="${o.state === st ? "on" : ""}" style="${o.state === st ? "" : `border-bottom:4px solid ${col(LV[o.kind][st])};`}${rec[o.id] && rec[o.id].rec === st ? "outline:2px dashed " + col(LV[o.kind][st]) + ";outline-offset:2px" : ""}">${rec[o.id] && rec[o.id].rec === st ? "★ " : ""}${LBL[o.kind][st]}</button>`).join("")}</div>`;
    const ago = iso => { if (!iso) return ""; const m = Math.round((Date.now() - Date.parse(iso)) / 60000);
      return m < 1 ? "just now" : m < 90 ? `${m} min ago` : m < 2880 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} d ago`; };
    const idx = sel ? items.indexOf(sel) : -1;
    const err = this._opErr ? `<div class="rc-banner" style="background:#ff7a4522;color:#ff8a5c">${this._opErr.replace(/[<&]/g, "")}<button data-opdismiss="1">OK</button></div>` : "";
    const place = this._opPlace
      ? `<div class="rc-banner">${this._opPlace.move ? "Tap the new spot on the map" : `Tap the map where the ${this._opPlace.kind} is`}<button data-opcancel="1">Cancel</button></div>` : "";
    const edit = sel && this._opEdit ? `<div class="rc-row" style="margin:8px 0 4px">
        <input data-opname="${sel.id}" value="${sel.name.replace(/"/g, "&quot;")}" maxlength="40" class="rc-in" style="flex:1 1 150px"/>
        <select data-oproomsel="${sel.id}" class="rc-in"><option value="">no room</option>${rooms.map(r => `<option value="${r.id}" ${sel.room === r.id ? "selected" : ""}>${r.name}</option>`).join("")}</select></div>
        <div class="rc-chips"><button data-opmove="${sel.id}" class="rc-mid">Move on map</button><button data-opdel="${sel.id}" class="rc-mid">Delete</button></div>` : "";
    const ctl = sel ? `<div class="rc-ctl2">
        <div class="rc-nav"><button data-opnav="-1" aria-label="previous">‹</button>
          <div class="rc-navt"><b>${sel.name}</b><small>${sel.kind === "register" ? "Register" : "Door"}${sel.room ? " · " + roomName(sel.room) : ""} · ${sel.state && lvl(sel) != null ? `~${Math.round(100 * sure(sel))}% sure it is ${(LBL[sel.kind][sel.state] || "").toLowerCase()} · last touched ${ago(sel.confirmed && Date.parse(sel.confirmed) > Date.parse(sel.changed || 0) ? sel.confirmed : sel.changed)}` : "not set yet"} · ${idx + 1} of ${items.length}</small></div>
          <button data-opnav="1" aria-label="next">›</button></div>
        ${rec[sel.id] ? `<p class="rc-sub" style="margin:8px 0 0;color:${rec[sel.id].match ? "#3de0a5" : "#ffd166"}">${rec[sel.id].match ? "✓ " : "★ Suggested: " + LBL[sel.kind][rec[sel.id].rec] + ". "}${esc(rec[sel.id].why)}</p>` : ""}
        ${big(sel)}
        ${lvl(sel) != null ? `<div class="rc-chips" style="margin-top:8px"><button data-opconfirm="${sel.id}" class="rc-mid">✓ Still correct (I just checked)</button></div>` : ""}
        <div class="rc-chips" style="margin-top:8px"><button data-opedit="1" class="rc-mid ${this._opEdit ? "on" : ""}">${this._opEdit ? "Done" : "Edit name / room / position"}</button></div>${edit}</div>`
      : `<p class="rc-sub">No registers or doors on this floor yet. Add one, then tap the map where it is.</p>`;
    const todo = (d.openings || []).filter(o => want(o)).sort((a, b) => a.floor - b.floor || a.y - b.y);
    const mode = (d.house || {}).mode;
    const sugBox = todo.length
      ? `<div class="rc-banner" style="flex-direction:column;align-items:stretch;gap:6px;background:#ffd16618"><div>Suggested changes now</div>${todo.map(o =>
          `<button data-opsel="${o.id}" data-opfl="${o.floor}" style="min-height:44px;text-align:left;justify-content:flex-start">${o.kind === "register" ? "▦" : "◔"} ${esc(o.name)} <b style="margin-left:8px;color:${col(LV[o.kind][rec[o.id].rec])}">→ ${LBL[o.kind][rec[o.id].rec]}</b></button>`).join("")}</div>`
      : Object.keys(rec).length ? `<p class="rc-sub" style="margin:0 0 8px;color:#3de0a5">✓ Everything matches the suggestions right now</p>`
      : (mode === "heat" || mode === "cool") ? "" : `<p class="rc-sub" style="margin:0 0 8px">No register suggestions right now (they come from the planner's own model; doors have none yet).</p>`;
    const tabs = floors.length > 1 ? `<div class="rc-seg">${floors.map(f => `<button data-opfloor="${f}" class="${f === this._floor ? "on" : ""}">${this._floorName(f)}</button>`).join("")}</div>` : "";
    const counts = a => ["register", "door"].map(kd => `${a.filter(o => o.kind === kd).length} ${kd}${a.filter(o => o.kind === kd).length === 1 ? "" : "s"}`).join(" · ");
    this._wrap.innerHTML = `${tabs}<div class="rc-main"><div class="rc-map"><svg viewBox="${vb.join(" ")}" data-opmap="1" style="border-radius:10px;${this._opPlace ? "cursor:crosshair" : ""}">
        <rect x="${vb[0]}" y="${vb[1]}" width="${vb[2]}" height="${vb[3]}" fill="#0a111d"/>${roomSvg}${items.map(marker).join("")}</svg>
        <div class="rc-pills">${items.map(pill).join("")}</div></div>
      <div class="rc-panel">${err}${place}${sugBox}${ctl}
        <div class="rc-chips" style="margin:10px 0 0"><button data-opconfirm="floor" class="rc-mid">✓ Everything on this floor is as shown</button></div>
        <div class="rc-chips" style="margin:10px 0"><button data-opadd="register" class="rc-mid">+ Register</button><button data-opadd="door" class="rc-mid">+ Door</button></div>
        <p class="rc-sub" style="margin:0">${this._floorName(this._floor)}: ${counts(items)}</p></div></div>`;
    const cur = this._wrap.querySelector(".rc-pill.on"); if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: "nearest", inline: "center" });
  }

  async _opSave(item) {
    try { this._data = await this._hass.callWS({ type: "room_climate/opening_save", item }); this._opErr = null; this._render(); }
    catch (e) { this._opErr = `Couldn't save "${item.name}": ${(e && e.message) || (e && e.code) || "error"}`; this._fail("opening_save", e); this._render(); }
  }
  _opChange(e) {
    if (this._config.page !== "openings" || !this._data) return;
    const t = e.target, id = t.dataset.opname || t.dataset.oproomsel;
    const o = (this._data.openings || []).find(x => x.id === id);
    if (!o) return;
    const { changed, ...rest } = o;
    if (t.dataset.opname) { const nm = t.value.trim(); if (nm) this._opSave({ ...rest, name: nm }); }
    else this._opSave({ ...rest, room: t.value || null });
  }
  _opClick(e) {
    const d = this._data; if (!d) return;
    const t = e.target.closest("[data-opfloor],[data-opsel],[data-opset],[data-opadd],[data-opmove],[data-opdel],[data-opcancel],[data-opedit],[data-opnav],[data-opdismiss],[data-opconfirm]");
    const items = d.openings || [];
    if (this._opPlace && (!t || !t.dataset.opcancel) && e.target.closest("svg[data-opmap]")) {  // a tap on the map places it
      const svg = this._wrap.querySelector("svg[data-opmap]"), pt = svg.createSVGPoint();
      pt.x = e.clientX; pt.y = e.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse()), x = +p.x.toFixed(1), y = +p.y.toFixed(1);
      const rm = d.rooms.find(r => (r.floor || 1) === this._floor && r.shape && x >= r.shape.x && x <= r.shape.x + r.shape.w && y >= r.shape.y && y <= r.shape.y + r.shape.h);
      const pl = this._opPlace; this._opPlace = null;
      if (pl.move) { const o = items.find(i => i.id === pl.move); if (o) { const { changed, ...rest } = o; this._opSave({ ...rest, x, y, floor: this._floor, room: rm ? rm.id : rest.room }); } }
      else {
        const n = items.filter(i => i.kind === pl.kind).length + 1, id = `${pl.kind.slice(0, 3)}-${Date.now().toString(36)}`;
        this._opSel = id;
        this._opSave({ id, kind: pl.kind, name: `${pl.kind === "register" ? "Register" : "Door"} ${n}${rm ? " · " + rm.name : ""}`.slice(0, 40), floor: this._floor, x, y, room: rm ? rm.id : null, state: "open" });
      }
      return;
    }
    if (!t) return;
    const ds = t.dataset;
    if (ds.opfloor) { this._floor = +ds.opfloor; this._opSel = null; this._opPlace = null; this._render(); }
    else if (ds.opcancel) { this._opPlace = null; this._render(); }
    else if (ds.opadd) { this._opPlace = { kind: ds.opadd }; this._render(); }
    else if (ds.opmove) { this._opPlace = { move: ds.opmove }; this._render(); }
    else if (ds.opdel) {
      const o = items.find(i => i.id === ds.opdel);
      if (o && confirm(`Delete "${o.name}"?`)) { this._opSel = null; this._hass.callWS({ type: "room_climate/opening_delete", id: o.id }).then(r => { this._data = r; this._render(); }).catch(err => this._fail("opening_delete", err)); }
    }
    else if (ds.opset) { const o = items.find(i => i.id === ds.opset); if (o) { const { changed, ...rest } = o; this._opSave({ ...rest, state: ds.st }); } }
    else if (ds.opsel) { if (ds.opfl) this._floor = +ds.opfl; this._opSel = ds.opsel; this._opPlace = null; this._render(); }
    else if (ds.opdismiss) { this._opErr = null; this._render(); }
    else if (ds.opconfirm) {
      const ids = ds.opconfirm === "floor" ? items.filter(i => i.floor === this._floor && i.state && i.state !== "unset").map(i => i.id) : [ds.opconfirm];
      if (ids.length) this._hass.callWS({ type: "room_climate/opening_confirm", ids }).then(r => { this._data = r; this._render(); }).catch(err => { this._opErr = "Couldn't confirm: " + ((err && err.message) || "error"); this._render(); });
    }
    else if (ds.opedit) { this._opEdit = !this._opEdit; this._render(); }
    else if (ds.opnav) {
      const fl = items.filter(i => i.floor === this._floor).sort((a, b) => a.y - b.y || a.x - b.x);
      if (fl.length) { const at = Math.max(0, fl.findIndex(i => i.id === this._opSel)); this._opSel = fl[(at + +ds.opnav + fl.length) % fl.length].id; this._opPlace = null; this._render(); }
    }
  }

  // Bounding box of a floor's room shapes plus margin (extra on top for the north arrow).
  _fit(rooms) {
    const sh = rooms.map(r => r.shape).filter(s => s && s.w);
    if (!sh.length) return undefined;
    const x0 = Math.min(...sh.map(s => s.x)), x1 = Math.max(...sh.map(s => s.x + s.w));
    const y0 = Math.min(...sh.map(s => s.y)), y1 = Math.max(...sh.map(s => s.y + s.h));
    const pad = .08 * Math.max(x1 - x0, y1 - y0);
    return { x: x0 - pad, y: y0 - pad * 1.7, w: x1 - x0 + pad * 2, h: y1 - y0 + pad * 2.7 };
  }

  _panel() {
    const room = this._data.rooms.find(r => r.id === this._sel);
    let el = this._wrap.querySelector(".rc-panel");
    if (this._popup()) {  // the room opens as a pop-up card over the page; the page itself keeps the overview
      if (el) el.innerHTML = (this._mainOp ? this._mainOpHtml() : "") + this._overview();
      if (!room) { this._closePop(); return; }
      el = this._popEl(room);
      if (!el) return;
    } else {
      if (this._mainOp) { const h = this._mainOpHtml(); if (h) { el.innerHTML = h + (room ? "" : this._overview()); if (!room) return; } }
      if (!room) { el.innerHTML = (this._mainOp ? this._mainOpHtml() : "") + this._overview(); return; }
    }
    const live = this._data.live[room.id] || {};
    const reading = live.temp == null ? "No sensor reading" : live.temp.toFixed(1) + "°F";
    if (!room.unit) {
      el.innerHTML = `<h3>${room.name}</h3><p class="rc-sub">${reading} · monitor only (no heating/cooling unit)</p>`;
      return;
    }
    if (this._roomPop) { el.innerHTML = this._dialPanel(room, live); this._dialBind(el, room); this._roomHist(room.id); return; }
    const step = (act, val) => `<div class="rc-step"><button data-act="${act}" data-d="-1" aria-label="Lower">−</button>
      <span>${val}°</span><button data-act="${act}" data-d="1" aria-label="Raise">+</button></div>`;
    const holding = room.hold_temp != null;
    const holdVal = this._holdTemp ?? room.hold_temp ?? live.target;
    const todayOf = (list, fmt) => (list || []).filter(e => e.days.includes(todayIdx()))
      .sort((a, b) => toMin(a.start) - toMin(b.start))
      .map(e => `${fmtTime(toMin(e.start))} → ${fmt(e)}`).join(" · ");
    const today = todayOf(room.schedule, e => `${e.temp}°`);
    const ptoday = todayOf(room.priority_schedule, e => `w${fmtW(e.priority)}`);
    const pnow = live.priority ?? room.priority;
    const ctlU = ((this._data.units_live || {})[room.unit] || {}).control;
    el.innerHTML = `${this._config.compact && !this._popup() ? `<button data-act="close-room" style="float:right">Close</button>` : ""}<h3>${room.name}</h3>
      <p class="rc-sub">${reading}${live.rh != null ? ` · ${Math.round(live.rh)}% RH${live.dew != null ? ` (dew point ${Math.round(live.dew)}°)` : ""}` : ""}</p>
      <div class="rc-row" style="margin:4px 0 2px"><span class="rc-lbl">Target now</span><b style="font-size:1.6em">${live.target}°</b></div>
      <p class="rc-sub" style="margin:0 0 6px">${isOurs(ctlU)
        ? `Room Climate in control · unit ${live.mode === "off" ? "idle" : live.mode}`
        : `<span style="color:#ffd166">its own thermostat is in control</span>`}</p>
      <div class="rc-sect"><h4>Hold${holding ? " · active" : ""}</h4>
        <div class="rc-row"><span class="rc-lbl">Hold at</span>${step("hold-step", holdVal)}</div>
        <div class="rc-row"><span class="rc-lbl">For</span><div class="rc-chips">
          ${[1, 2, 4, 8].map(h => `<button data-act="hold" data-h="${h}">${h} h</button>`).join("")}
          ${holding ? `<button data-act="hold-clear">Clear</button>` : ""}</div></div></div>
      <div class="rc-sect"><h4>Temperature vs target</h4>${this._roomChart(room)}</div>
      <div class="rc-sect"><h4>Schedule</h4>
        <p class="rc-sub" style="margin:8px 0">${today || "No schedule for today — using the default temperature."}</p>
        <button data-act="sched" style="width:100%">Edit schedule…</button></div>
      <details class="rc-sect"${this._advOpen ? " open" : ""} data-adv="1"><summary style="cursor:pointer;padding:10px 0;color:var(--secondary-text-color,#9aa7b8)">Advanced: default temperature and weight</summary>
        <div class="rc-row"><span class="rc-lbl">Default temp</span>${step("def", room.default_temp)}</div>
        <div class="rc-row"><span class="rc-lbl">${(room.priority_schedule || []).length ? "Default weight" : "Weight"}</span>
          <div class="rc-chips" title="How much this room's comfort counts against the others'; allowed error is about 1/√weight °F">${LADDER.map(n => `<button data-act="prio" data-v="${n}" class="${n === +room.priority ? "on" : ""}">${n}</button>`).join("")}</div></div>
        <p class="rc-sub" style="margin:0 0 6px">Weight now ${fmtW(pnow)} → allowed error ±${allowable(pnow)}°</p>
        <p class="rc-sub" style="margin:8px 0">Weight schedule today: ${ptoday || "none — the default weight applies"}</p>
        <button data-act="psched" style="width:100%">Edit weight schedule…</button></details>`;
    this._roomHist(room.id);
  }


  // ---------- the pop-up's thermostat view: two concentric dials (outer: temperature, inner: weight), how long to hold, the schedule ----------
  _pending(room, live) {
    if (!this._pend || this._pend.id !== room.id) this._pend = { id: room.id, t: live.target, w: nearestRung(live.priority ?? room.priority) };
    return this._pend;
  }
  static _pol(r, f) { const a = (-135 + 270 * f) * Math.PI / 180; return [150 + r * Math.sin(a), 150 - r * Math.cos(a)]; }
  static _arc(r, f0, f1) {
    const [x0, y0] = RoomMapCard._pol(r, f0), [x1, y1] = RoomMapCard._pol(r, f1);
    return `M${x0.toFixed(1)} ${y0.toFixed(1)}A${r} ${r} 0 ${(f1 - f0) * 270 > 180 ? 1 : 0} 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  }
  _dialInner(room, live) {
    const P = this._pending(room, live), A = RoomMapCard._arc, pol = RoomMapCard._pol, rT = 128, rW = 92;
    const fT = v => clamp((v - TEMP_MIN) / (TEMP_MAX - TEMP_MIN), 0, 1), fW = i => i / (LADDER.length - 1);
    const dT = Math.abs(P.t - live.target) > 0.01, dW = P.w !== nearestRung(live.priority ?? room.priority);
    const CT = "#3fa9ff", CW = "#b692f6", ring = (r, c, f, fnow, fread, dirty) => {
      const [tx, ty] = pol(r, f), [nx, ny] = pol(r, fnow);
      return `<path d="${A(r, 0, 1)}" fill="none" stroke="#ffffff1f" stroke-width="16" stroke-linecap="round"/>
        ${f > 0 ? `<path d="${A(r, 0, f)}" fill="none" stroke="${c}" stroke-width="16" stroke-linecap="round" opacity="${dirty ? 1 : .8}"/>` : ""}
        ${dirty ? `<circle cx="${nx.toFixed(1)}" cy="${ny.toFixed(1)}" r="5" fill="none" stroke="#fff" stroke-opacity=".7" stroke-width="2"/>` : ""}
        ${fread != null ? `<circle cx="${pol(r, fread)[0].toFixed(1)}" cy="${pol(r, fread)[1].toFixed(1)}" r="3.5" fill="#fff"/>` : ""}
        <circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="14" fill="${c}" stroke="#fff" stroke-width="3"/>`;
    };
    const w = LADDER[P.w], read = live.temp;
    const lbl = (x, y, t, c) => `<text x="${x}" y="${y}" text-anchor="middle" font-size="11" fill="${c}" fill-opacity=".8">${t}</text>`;
    return ring(rT, CT, fT(P.t), fT(live.target), read == null ? null : fT(read), dT) + ring(rW, CW, fW(P.w), fW(nearestRung(live.priority ?? room.priority)), null, dW) +
      lbl(60, 262, `${TEMP_MIN}°`, CT) + lbl(240, 262, `${TEMP_MAX}°`, CT) + lbl(86, 238, `w${LADDER[0]}`, CW) + lbl(214, 238, `w${LADDER[LADDER.length - 1]}`, CW) +
      `<text x="150" y="146" text-anchor="middle" font-size="44" font-weight="600" fill="currentColor">${read == null ? "—" : read.toFixed(1) + "°"}</text>
       <text x="150" y="170" text-anchor="middle" font-size="15" fill="${dT ? CT : "currentColor"}" fill-opacity="${dT ? 1 : .7}">target ${Math.round(P.t)}°${dT ? " (new)" : ""}</text>
       <text x="150" y="190" text-anchor="middle" font-size="13" fill="${dW ? CW : "currentColor"}" fill-opacity="${dW ? 1 : .7}">weight ${fmtW(w)} · ±${allowable(w)}°${dW ? " (new)" : ""}</text>`;
  }
  _holdBox(room, live) {
    const P = this._pending(room, live), dT = Math.abs(P.t - live.target) > 0.01, dW = P.w !== nearestRung(live.priority ?? room.priority);
    const hu = room.hold_until ? Date.parse(room.hold_until) : null;
    const active = (room.hold_temp != null || room.hold_priority != null) && (hu == null || hu > Date.now());
    const what = [dT ? `${Math.round(P.t)}°` : "", dW ? `weight ${fmtW(LADDER[P.w])}` : ""].filter(Boolean).join(" · ");
    const left = active ? `<div class="rc-banner" style="background:#3fa9ff14;color:inherit;margin:0 0 8px">Holding ${[room.hold_temp != null ? room.hold_temp + "°" : "", room.hold_priority != null ? "weight " + fmtW(room.hold_priority) : ""].filter(Boolean).join(" · ")}${hu ? ` until ${new Date(hu).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : ""}<button data-act="dclear">Clear hold</button></div>` : "";
    return `${left}<div class="rc-sub" style="margin:6px 0 4px">${what ? `Hold ${what} for` : "Turn a dial, then choose how long to hold it"}</div>
      <div class="rc-chips" style="display:flex;gap:6px">${[1, 2, 4, 8].map(h => `<button data-act="dhold" data-h="${h}" style="flex:1" ${what ? "" : "disabled"}>${h} h</button>`).join("")}</div>`;
  }
  _dialPanel(room, live) {
    const P = this._pending(room, live), ctlU = ((this._data.units_live || {})[room.unit] || {}).control;
    const pnow = live.priority ?? room.priority;
    const step = (act, val) => `<div class="rc-step"><button data-act="${act}" data-d="-1" aria-label="Lower">−</button><span>${val}</span><button data-act="${act}" data-d="1" aria-label="Raise">+</button></div>`;
    const stepT = (act, val) => `<div class="rc-step"><button data-act="${act}" data-d="-1" aria-label="Lower">−</button><span>${val}°</span><button data-act="${act}" data-d="1" aria-label="Raise">+</button></div>`;
    return `<p class="rc-sub" style="text-align:center;margin:0">${live.rh != null ? `${Math.round(live.rh)}% RH · ` : ""}${isOurs(ctlU) ? `unit ${live.mode === "off" ? "idle" : live.mode}` : `<span style="color:#ffd166">its own thermostat is in control</span>`}</p>
      <svg class="rc-dial" viewBox="0 0 300 275" data-dial="1">${this._dialInner(room, live)}</svg>
      <div class="rc-dkey" data-slot="dkey"><span style="color:#3fa9ff;align-self:center">Temp</span>${stepT("dial-t", Math.round(P.t))}<span style="color:#b692f6;align-self:center">Weight</span>${step("dial-w", "w" + fmtW(LADDER[P.w]))}</div>
      <div data-slot="hold">${this._holdBox(room, live)}</div>
      <button data-act="sched" style="width:100%;margin-top:12px">Temperature &amp; weight schedule…</button>
      <details class="rc-sect"${this._histOpen ? " open" : ""} data-hist="1"><summary style="cursor:pointer;padding:10px 0;color:var(--secondary-text-color,#9aa7b8)">History: temperature vs target</summary>${this._roomChart(room)}</details>
      <details class="rc-sect"${this._advOpen ? " open" : ""} data-adv="1"><summary style="cursor:pointer;padding:10px 0;color:var(--secondary-text-color,#9aa7b8)">Advanced: default temperature and weight</summary>
        <div class="rc-row"><span class="rc-lbl">Default temp</span>${stepT("def", room.default_temp)}</div>
        <div class="rc-row"><span class="rc-lbl">${(room.priority_schedule || []).length ? "Default weight" : "Weight"}</span>
          <div class="rc-chips" title="How much this room's comfort counts against the others'; allowed error is about 1/√weight °F">${LADDER.map(n => `<button data-act="prio" data-v="${n}" class="${n === +room.priority ? "on" : ""}">${n}</button>`).join("")}</div></div>
        <p class="rc-sub" style="margin:0 0 6px">Weight now ${fmtW(pnow)} → allowed error ±${allowable(pnow)}°</p></details>`;
  }
  // The 15 s refresh of an open room pop-up: update the dial, the hold box and the chart in place. Rebuilding the whole panel
  // collapsed the history section and reset its scroll.
  _roomLive() {
    if (this._dialDrag) return;
    const room = this._data.rooms.find(r => r.id === this._sel);
    if (!room || !room.unit) return;
    this._dialRefresh(room);
    this._roomHist(room.id);
  }
  // Redraw the dials, their steppers and the hold box in place (the dial element itself stays, so a drag keeps its pointer).
  _dialRefresh(room) {
    const m = this._modal; if (!m) return;
    const live = this._data.live[room.id] || {}, P = this._pending(room, live);
    const svg = m.querySelector("svg[data-dial]"); if (svg) svg.innerHTML = this._dialInner(room, live);
    const k = m.querySelector('[data-slot="dkey"]');
    if (k) { const sp = k.querySelectorAll(".rc-step span"); if (sp[0]) sp[0].textContent = Math.round(P.t) + "°"; if (sp[1]) sp[1].textContent = "w" + fmtW(LADDER[P.w]); }
    const h = m.querySelector('[data-slot="hold"]'); if (h) h.innerHTML = this._holdBox(room, live);
  }
  _dialBind(el, room) {
    const svg = el.querySelector("svg[data-dial]"); if (!svg) return;
    const set = (e, ring) => {
      const p = this._svgPt(e, svg), dx = p.x - 150, dy = p.y - 150;
      let a = Math.atan2(dx, -dy) * 180 / Math.PI;  // 0 at 12 o'clock, clockwise
      a = a > 135 ? 135 : a < -135 ? -135 : a;      // the gap at the bottom clamps to the nearer end
      const f = (a + 135) / 270, live = this._data.live[room.id] || {}, P = this._pending(room, live);
      if (ring === "t") P.t = clamp(Math.round(TEMP_MIN + f * (TEMP_MAX - TEMP_MIN)), TEMP_MIN, TEMP_MAX);
      else P.w = clamp(Math.round(f * (LADDER.length - 1)), 0, LADDER.length - 1);
      this._dialRefresh(room);
    };
    svg.addEventListener("pointerdown", e => {
      const p = this._svgPt(e, svg), r = Math.hypot(p.x - 150, p.y - 150);
      const ring = r > 110 ? "t" : r > 55 ? "w" : null;
      if (!ring) return;
      this._dialDrag = ring;
      try { svg.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events in tests */ }
      set(e, ring);
    });
    svg.addEventListener("pointermove", e => { if (this._dialDrag) set(e, this._dialDrag); });
    const end = () => { this._dialDrag = null; };
    svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  }

  // Fetch (at most once a minute per room and span) the selected room's reading vs target; redraw only its chart.
  // Room pop-up (card config `room_popup: true`, on by default with `compact`): a tapped room's temperature info in a card over the page.
  _popup() { return this._config.page !== "openings" && (this._config.room_popup ?? this._config.compact) === true; }
  _popEl(room) {
    if (!this._roomPop) {
      if (this._modal) return null;  // another editor is open: leave it alone
      const m = this._modal = document.createElement("div");
      m.className = "rc-modal";
      m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="${room.name.replace(/[<&"]/g, "")}">
        <header><h3>${room.name.replace(/[<&]/g, "")}</h3><button data-x="close" aria-label="Close">✕</button></header>
        <div class="rc-body"><div class="rc-panel" data-slot="room"></div></div></div>`;
      document.body.append(m);
      this._roomPop = true;
      m.addEventListener("click", e => {
        if (e.target.closest("[data-x]") || e.target.classList.contains("rc-modal")) { this._closePop(); this._sel = null; this._render(); return; }
        this._click(e);
      });
      m.addEventListener("toggle", e => {
        if (e.target.dataset && e.target.dataset.adv) this._advOpen = e.target.open;
        if (e.target.dataset && e.target.dataset.hist) this._histOpen = e.target.open;
      }, true);
      this._onKey = e => { if (e.key === "Escape") { this._closePop(); this._sel = null; this._render(); } };
      document.addEventListener("keydown", this._onKey);
    }
    return this._modal.querySelector('[data-slot="room"]');
  }
  _closePop() { if (this._roomPop) this._closeSchedule(); }

  async _roomHist(id, force = false) {
    const hours = this._rhHours || 24, c = this._rh;
    if (!force && c && c.id === id && c.hours === hours && Date.now() - c.at < 60000) return;
    if (this._rhBusy) return;
    this._rhBusy = true;
    try {
      const d = await this._hass.callWS({ type: "room_climate/room_history", room_id: id, hours });
      this._rh = { id, hours, at: Date.now(), points: d.points, pred: d.pred || {}, hum: await this._humHist(id, hours) };
      const el = ((this._roomPop && this._modal) || this._wrap || document).querySelector(".rc-hist");
      if (el && this._sel === id) el.outerHTML = this._roomChart(this._data.rooms.find(r => r.id === id));
    } catch (e) { this._rh = { id, hours, at: Date.now(), points: [] }; }
    finally { this._rhBusy = false; }
  }

  // The room's humidity sensor's history (HA's own recorder, so it reaches back before Room Climate logged humidity): [[ms, %], ...].
  async _humHist(id, hours) {
    const room = this._data.rooms.find(r => r.id === id) || {};
    const s = room.sensor || "";
    const eid = room.humidity_sensor || (s.endsWith("_temperature") ? s.slice(0, -"_temperature".length) + "_humidity" : null);
    if (!eid) return [];
    try {
      const now = new Date(), start = new Date(now.getTime() - hours * 3600000);
      const r = await this._hass.callWS({ type: "history/history_during_period", start_time: start.toISOString(), end_time: now.toISOString(),
        entity_ids: [eid], minimal_response: true, no_attributes: true, significant_changes_only: false });
      return ((r || {})[eid] || []).map(x => {
        const t = x.lu != null ? x.lu * 1000 : x.lc != null ? x.lc * 1000 : Date.parse(x.last_updated || x.last_changed);
        return [t, parseFloat(x.s != null ? x.s : x.state)];
      }).filter(p => isFinite(p[0]) && isFinite(p[1]));
    } catch (e) { return []; }
  }

  // Humidity under the temperature chart, on the same time axis (a second panel, not a second scale): the room's relative humidity
  // against the 30-60% band usually considered comfortable.
  _humChart(hum, hours) {
    if (!hum || hum.length < 2) return "";
    const W = 320, H = 110, L = 34, R = 8, T = 8, B = 18;
    const t1 = Date.now(), t0 = t1 - hours * 3600000;
    const v = hum.map(p => p[1]);
    let lo = Math.floor((Math.min(...v, 30) - 3) / 5) * 5, hi = Math.ceil((Math.max(...v, 60) + 3) / 5) * 5;
    const x = t => L + (W - L - R) * (t - t0) / (t1 - t0), y = q => T + (H - T - B) * (1 - (q - lo) / (hi - lo));
    let g = "";
    for (let q = Math.ceil(lo / 10) * 10; q <= hi; q += 10)
      g += `<line x1="${L}" x2="${W - R}" y1="${y(q)}" y2="${y(q)}" stroke="currentColor" stroke-opacity=".12"/>` +
           `<text x="${L - 4}" y="${y(q) + 4}" text-anchor="end" font-size="10" fill="currentColor" fill-opacity=".6">${q}%</text>`;
    const path = hum.filter(p => p[0] >= t0).map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
    const last = hum[hum.length - 1][1];
    return `<div class="rc-sub" style="margin:8px 0 2px">Humidity · now <b>${Math.round(last)}%</b></div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;display:block"><rect x="${L}" y="${y(60)}" width="${W - L - R}" height="${y(30) - y(60)}" fill="#2bb3a7" fill-opacity=".10"/>
        ${g}<path d="${path}" fill="none" stroke="#2bb3a7" stroke-width="2" stroke-linejoin="round"/></svg>
      <div class="rc-legend"><span><b style="color:#2bb3a7">━</b> relative humidity</span><span>▒ 30–60%</span></div>`;
  }

  // Reading (solid) against its target (dashed step) with the room's allowed-error band, from the 5-minute samples.
  _roomChart(room) {
    const hours = this._rhHours || 24, c = this._rh;
    const btns = [6, 24, 72].map(h => `<button data-act="rh" data-h="${h}" class="${h === hours ? "on" : ""}">${h} h</button>`).join("");
    const head = `<div class="rc-chips" style="margin:4px 0">${btns}</div>`;
    const pts = c && c.id === room.id && c.hours === hours ? c.points : null;
    if (!pts) return `<div class="rc-hist">${head}<p class="rc-sub">Loading…</p></div>`;
    if (pts.length < 2) return `<div class="rc-hist">${head}<p class="rc-sub">No history yet.</p></div>`;
    const W = 320, H = 170, L = 34, R = 8, T = 8, B = 20;
    const ms = pts.map(p => Date.parse(p[0])), t1 = Date.now(), t0 = t1 - hours * 3600000;
    const vals = pts.flatMap(p => [p[1], p[2]]).filter(v => v != null);
    let lo = Math.floor(Math.min(...vals) - 1), hi = Math.ceil(Math.max(...vals) + 1);
    if (hi - lo < 4) { lo -= 1; hi += 1; }
    const x = t => L + (W - L - R) * (t - t0) / (t1 - t0), y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
    const step = Math.max(1, Math.ceil((hi - lo) / 5));
    let g = "";
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step)
      g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="currentColor" stroke-opacity=".12"/>` +
           `<text x="${L - 4}" y="${y(v) + 4}" text-anchor="end" font-size="10" fill="currentColor" fill-opacity=".6">${v}°</text>`;
    const tick = hours <= 6 ? 1 : hours <= 24 ? 6 : 24;
    for (let t = Math.ceil(t0 / (tick * 3600000)) * tick * 3600000; t <= t1; t += tick * 3600000) {
      const d = new Date(t), lbl = tick >= 24 ? ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d.getDay()] : `${d.getHours() % 12 || 12}${d.getHours() < 12 ? "a" : "p"}`;
      g += `<text x="${x(t)}" y="${H - 5}" text-anchor="middle" font-size="10" fill="currentColor" fill-opacity=".6">${lbl}</text>`;
    }
    const prd = (c.pred && c.pred[this._rhPred || "60"]) || [];
    const predPath = prd.filter(p => Date.parse(p[0]) >= t0).map((p, i) => `${i ? "L" : "M"}${x(Date.parse(p[0])).toFixed(1)},${y(Math.max(lo, Math.min(hi, p[1]))).toFixed(1)}`).join("");
    const ok = pts.filter(p => p[1] != null && p[2] != null);
    const seg = (f) => ok.map((p, i) => `${i ? "L" : "M"}${x(Date.parse(p[0])).toFixed(1)},${y(f(p)).toFixed(1)}`).join("");
    const stepPath = ok.map((p, i) => `${i ? `H${x(Date.parse(p[0])).toFixed(1)}V` : "M"}${i ? "" : x(Date.parse(p[0])).toFixed(1) + ","}${y(p[2]).toFixed(1)}`).join("");
    const band = ok.length ? `<path d="${ok.map((p, i) => `${i ? "L" : "M"}${x(Date.parse(p[0])).toFixed(1)},${y(p[2] + allowable(p[3] || 1)).toFixed(1)}`).join("")}` +
      `${[...ok].reverse().map(p => `L${x(Date.parse(p[0])).toFixed(1)},${y(p[2] - allowable(p[3] || 1)).toFixed(1)}`).join("")}Z" fill="var(--primary-color, #03a9f4)" fill-opacity=".14"/>` : "";
    const last = ok[ok.length - 1];
    return `<div class="rc-hist">${head}<svg viewBox="0 0 ${W} ${H}" style="width:100%;display:block">${g}${band}` +
      `<path d="${stepPath}" fill="none" stroke="currentColor" stroke-opacity=".7" stroke-width="1.5" stroke-dasharray="4 3"/>` +
      (predPath ? `<path d="${predPath}" fill="none" stroke="#ffb454" stroke-width="1.6" stroke-linejoin="round"/>` : "") +
      `<path d="${seg(p => p[1])}" fill="none" stroke="var(--primary-color, #03a9f4)" stroke-width="2" stroke-linejoin="round"/></svg>` +
      `<div class="rc-legend"><span><b style="color:var(--primary-color, #03a9f4)">━</b> temperature ${last ? last[1] + "°" : ""}</span><span>┅ target ${last ? last[2] + "°" : ""}</span><span>▒ allowed error</span>${predPath ? `<span><b style="color:#ffb454">━</b> model's guess ${this._rhPred === "120" ? "2 h" : "1 h"} earlier</span>` : ""}</div>
      ${prd.length ? `<div class="rc-chips" style="margin:4px 0"><button data-act="rpred" data-v="60" class="${this._rhPred !== "120" ? "on" : ""}">1 h ahead</button><button data-act="rpred" data-v="120" class="${this._rhPred === "120" ? "on" : ""}">2 h ahead</button></div>` : ""}${this._humChart(c.hum, hours)}</div>`;
  }

  // A unit's real state (from HA) next to what the controller wants. Shared by the home panel and diagnostics.
  _unitStatus(x) {
    const d = this._data;
    const a = x.actual;  // what the unit is really doing; x.mode/x.setpoint are what Room Climate wants
    const am = a ? (a.state === "heat_cool" ? "auto" : a.state) : x.mode;
    const cls = am === "heat" ? "heat" : am === "cool" ? "cool" : "off";
    const sp = a && a.setpoint != null ? Math.round(a.setpoint) : null;
    const fmt = (m, t) => m === "off" ? "off" : `${m}${t != null ? ` ${t}°` : ""}`;
    const actual = !a ? "no data" : a.state === "unavailable" ? "unavailable"
      : [fmt(am, sp), a.action && a.action !== "off" && a.action !== "idle" ? a.action : null, a.temp != null ? `reads ${a.temp.toFixed(1)}°` : null].filter(Boolean).join(" · ");
    const big = !a ? "—" : a.state === "unavailable" ? "N/A" : am === "off" ? "OFF" : `${am === "heat" ? "▲" : am === "cool" ? "▼" : "●"} ${sp ?? "—"}°`;
    const wantTxt = fmt(x.mode, x.mode === "off" ? null : x.setpoint != null ? Math.round(x.setpoint) : null);
    const same = a && a.state !== "unavailable" && x.mode === (am === "auto" ? "heat_cool" : am) && (x.mode === "off" || x.setpoint == null || sp === Math.round(x.setpoint));
    const ctl = x.control || "thermostat", ours = ctl !== "thermostat";
    const ready = d.model_ready || { ok: false, why: [] };
    // Who's in control, and buttons to hand the unit over.
    const badge = ctl === "model" ? `<span class="rc-ctl md" title="The model-based controller sets this unit's mode and temperature">MODEL IN CONTROL</span>`
      : ours ? `<span class="rc-ctl rc" title="Room Climate sets this unit's mode and temperature">ROOM CLIMATE IN CONTROL</span>`
      : `<span class="rc-ctl" title="The unit runs on its own thermostat mode and setpoint">THERMOSTAT IN CONTROL</span>`;
    const btn = (id, c, label, extra = "") => `<button class="rc-hand" data-act="ctl" data-u="${id}" data-c="${c}" ${extra}>${label}</button>`;
    const why = ready.ok ? "Hand this unit to the model-based controller" : "Not ready yet: " + (ready.why || []).slice(0, 3).join("; ").replace(/"/g, "'");
    const hand = id => ctl === "thermostat" ? btn(id, "room_climate", "Let Room Climate control")
      : ctl === "model" ? btn(id, "thermostat", "Hand to thermostat") + btn(id, "room_climate", "Back to Room Climate")
      : btn(id, "thermostat", "Hand to thermostat") + btn(id, "model", "Let the model control", `title="${why}" ${ready.ok ? "" : "disabled"}`);
    return { cls, big, actual, wantTxt, same, a, ours, badge, hand, wantLbl: ours ? "Commanding" : "Would set" };
  }

  /* ---------- system overview (nothing selected) ---------- */
  // Home panel (nothing selected): just what each heat pump is doing.
  _overview() {
    const d = this._data, units = d.units || [], ul = d.units_live || {};
    const tiles = units.map(u => {
      const x = ul[u.id]; if (!x) return "";
      const st = this._unitStatus(x);
      const warn = st.ours && st.a && !st.same;
      return `<div class="rc-tile ${st.cls}"><div class="nm">${(u.name || u.id).replace(/ (air handler|minisplit)$/i, "")}</div>
        ${st.badge}<div class="big">${st.big}</div>
        <div class="why"><b>Actual</b> · ${st.actual}</div>
        <div class="why" style="${warn ? "color:#ffd166" : ""}"><b>${st.wantLbl}</b> · ${st.wantTxt}${x.reason ? ` · ${x.reason}` : ""}${warn ? " ⚠" : st.ours && st.a ? " ✓" : ""}</div>
        ${this._admin ? st.hand(u.id) : ""}</div>`;
    }).join("");
    const house = d.house && d.house.mode ? `<p class="rc-sub" style="margin:0 0 6px">House mode: <b>${d.house.mode}</b> · ${d.house.reason || ""}</p>` : "";
    const db = (d.settings_effective || {}).deadband ?? 1;
    const top = units.flatMap(u => ((ul[u.id] || {}).rooms || []).map((r, _, all) => ({ ...r, drv: all.length > 1 && ul[u.id].driver === r.id })))
      .sort((a, b) => b.priority - a.priority || a.name.localeCompare(b.name)).slice(0, 3);
    const pr = top.map(r => {
      const c = r.delta == null ? "" : r.delta > db ? "hot" : r.delta < -db ? "cold" : "ok";
      return `<button class="rc-pr" data-room="${r.id}"><span class="nm">${r.name}${r.drv ? `<span class="star" title="Driving its unit">★</span>` : ""}
        ${pipsHtml(r.priority)}</span>
        <span class="rc-d ${c}">${r.temp == null ? "—" : r.temp.toFixed(1) + "°"} <small>→ ${r.target}°</small></span></button>`;
    }).join("");
    const ex = d.experiment, hm = iso => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    const expSect = ex
      ? `<div class="rc-sect" style="border:1px solid #b692f6;border-radius:10px;padding:8px 10px"><h4 style="color:#b692f6">Experiment running</h4>
          <p class="rc-sub" style="margin:4px 0">Now: <b>${ex.now}</b>${ex.block_end ? ` until ${hm(ex.block_end)}` : ""}. Ends ${hm(ex.end)} (normal control from ${hm(new Date(Date.parse(ex.end) - 3600e3).toISOString())}).</p>
          <button data-act="exp-stop" style="width:100%">Stop experiment</button></div>`
      : `<div class="rc-sect"><h4>Experiment while nobody's home</h4>
          <p class="rc-sub" style="margin:4px 0">The units take turns so the model learns faster. Rooms may drift a few degrees.</p>
          <div class="rc-chips" style="display:flex;gap:6px">${[4, 6, 8, 10].map(h => `<button data-act="exp-start" data-h="${h}" style="flex:1">${h} h</button>`).join("")}</div></div>`;
    // An experiment shows on the everyday view too (rooms may be off target), just without the controls.
    const expUser = ex ? `<div class="rc-sect"><p class="rc-sub" style="margin:4px 0"><b>Learning run</b> until ${hm(ex.end)}: rooms may be a few degrees off.</p></div>` : "";
    if (this._config.compact && !this._admin) return `${this._statusLine()}${expUser}<p class="rc-sub" style="margin:12px 0">Tap a room to adjust it.</p>`;
    return `${this._statusLine()}${this._admin ? this._adminTop() : ""}<h3>Heat pumps</h3>${house}<div class="rc-units">${tiles}</div>
      ${this._admin ? this._plannerHtml() + this._metricsHtml() : ""}
      ${this._admin ? expSect : expUser}
      ${pr ? `<div class="rc-sect"><h4>Most important rooms now</h4>${pr}</div>` : ""}
      <p class="rc-sub" style="margin:12px 0">Tap a room to adjust it.</p>
      ${this._admin ? `<div class="rc-chips" style="display:flex;gap:8px"><button data-act="diag" style="flex:1">Diagnostics</button>
        <button data-act="model" style="flex:1">Model</button>
        <button data-act="balance" style="flex:1">Balance</button></div>` : ""}`;
  }

  // One line for everyone: what the house is doing, how close it is, and the next scheduled change.
  _statusLine() {
    const d = this._data, h = d.house || {}, sc = d.score;
    const mode = h.mode === "heat" ? "Heating" : h.mode === "cool" ? "Cooling" : "Idle";
    const err = sc ? sc.weighted_rms_F : null;
    const how = err == null ? "" : err <= 0.8 ? ` · on target (within ${err.toFixed(1)}°)` : err <= 1.5 ? ` · close (within ${err.toFixed(1)}°)` : ` · catching up (${err.toFixed(1)}° off)`;
    // the soonest schedule change today among rooms with a unit
    const now = new Date(), nowMin = now.getHours() * 60 + now.getMinutes();
    let next = null;
    for (const r of d.rooms || []) {
      if (!r.unit) continue;
      for (const e of r.schedule || []) {
        if (!e.days.includes(todayIdx())) continue;
        const m = toMin(e.start);
        if (m > nowMin && (!next || m < next.m)) next = { m, name: r.name, t: e.temp };
      }
    }
    return `<div class="rc-banner" style="background:#3fa9ff14;color:inherit;font-weight:500;margin-bottom:10px">${mode}${how}${next ? ` · ${next.name} → ${next.t}° at ${fmtTime(next.m)}` : ""}</div>`;
  }

  // Admin: what needs attention, settings that aren't at their default, and notes (temporary changes to undo later).
  _adminTop() {
    const d = this._data, esc = t => String(t).replace(/[<&]/g, "");
    const col = { bad: "#ff8a5c", warn: "#ffd166", info: "#9aa7b8" };
    const hl = (d.health || []).map(x => `<div style="color:${col[x.level] || "inherit"};margin:3px 0">${x.level === "bad" ? "●" : x.level === "warn" ? "▲" : "ℹ"} ${esc(x.text)}</div>`).join("");
    const nd = (d.nondefault || []).map(x => `<span title="default ${esc(JSON.stringify(x.default))}" style="display:inline-block;margin:2px 8px 2px 0">${esc(x.key)} = <b>${esc(JSON.stringify(x.value))}</b></span>`).join("");
    const notes = (d.notes || []).map(n => `<div style="margin:3px 0">${esc(n.text)} <small style="opacity:.6">${new Date(n.at).toLocaleDateString()}</small>
      <button data-act="note-del" data-id="${n.id}" style="min-height:28px;padding:0 8px;margin-left:6px">✓ done</button></div>`).join("");
    return `<div class="rc-sect" style="border:none;margin-top:0">
      ${hl ? `<h4>Needs attention</h4><div style="margin:4px 0 8px">${hl}</div>` : `<p class="rc-sub" style="margin:0 0 6px;color:#3de0a5">✓ Nothing needs attention</p>`}
      <h4>Temporary changes and notes</h4><div style="margin:4px 0">${notes || `<span class="rc-sub">No notes.</span>`}</div>
      <div class="rc-row" style="margin:4px 0"><input class="rc-in" data-note="1" placeholder="Add a note (e.g. a temporary change to undo)" style="flex:1 1 200px"/><button data-act="note-add" class="rc-mid">Add</button></div>
      ${nd ? `<details><summary class="rc-sub" style="cursor:pointer">${(d.nondefault || []).length} settings not at their default</summary><div class="rc-sub" style="margin:4px 0">${nd}</div></details>` : ""}</div>`;
  }

  // Admin: what the joint planner is doing for the next two hours, per unit and block.
  _plannerHtml() {
    const p = this._data.planner;
    if (!p) return `<div class="rc-sect"><h4>Planner now</h4><p class="rc-sub">No plan yet.</p></div>`;
    const names = Object.fromEntries((this._data.units || []).map(u => [u.id, (u.name || u.id).replace(/ (air handler|minisplit)$/i, "")]));
    let acc = 0;
    const heads = (p.block_min || []).map(m => { const h = acc; acc += m; return `+${h}`; });
    const cell = l => { const c = l === "sleep" ? "#667085" : l === "off" ? "#98a2b3" : l.startsWith("sp@-") ? "#3fa9ff" : l.startsWith("sp@+0") ? "#3de0a5" : "#ff8a5c";
      return `<td style="text-align:center"><span style="display:inline-block;min-width:44px;padding:2px 4px;border-radius:6px;background:${c}26;color:${c}">${planLabel(l)}</span></td>`; };
    const rows = Object.entries(p.pattern || {}).map(([u, pat]) => `<tr><td>${names[u] || u}</td>${pat.map(cell).join("")}</tr>`).join("");
    const when = p.at ? new Date(p.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
    return `<div class="rc-sect"><h4>Planner now · ${p.house === "off" ? "idle" : p.house}</h4>
      <p class="rc-sub" style="margin:4px 0">Setpoint per unit for the next two hours, relative to its rooms' target (minutes from now). Planned at ${when}, ${p.flips_24h} heat/cool switches in 24 h.</p>
      <table class="rc-tbl"><tr><th>Unit</th>${heads.map(h => `<th style="text-align:center">${h}</th>`).join("")}</tr>${rows}</table></div>`;
  }

  // Admin: the numbers we judge the controller by, one row per day.
  _metricsHtml() {
    if (!this._metrics || Date.now() - (this._metricsAt || 0) > 600000) this._metricsLoad();
    const m = this._metrics;
    if (!m) return `<div class="rc-sect"><h4>This week</h4><p class="rc-sub">Loading…</p></div>`;
    const ids = (this._data.units || []).map(u => u.id);
    const names = Object.fromEntries((this._data.units || []).map(u => [u.id, (u.name || u.id).replace(/ (air handler|minisplit)$/i, "")]));
    const head = `<tr><th>Day</th><th>House error</th><th>Flips</th>${ids.map(u => `<th>${names[u]}<br><small>starts · median run</small></th>`).join("")}</tr>`;
    const rows = m.map(r => `<tr><td>${r.day.slice(5)}${r.minutes < 1400 ? ` <small>(${Math.round(r.minutes / 60)} h)</small>` : ""}</td><td>${r.house_error == null ? "—" : r.house_error.toFixed(2) + "°"}</td><td>${r.flips}</td>${ids.map(u => {
      const x = (r.units || {})[u] || {};
      return `<td class="${x.short_pct > 50 ? "bad" : x.short_pct > 25 ? "warn" : "ok"}">${x.starts ?? "—"} · ${x.median_run == null ? "—" : x.median_run + " min"}</td>`; }).join("")}</tr>`).join("");
    return `<div class="rc-sect"><h4>This week</h4><table class="rc-tbl">${head}${rows}</table>
      <p class="rc-sub" style="margin:4px 0 0">Cell colour: share of runs shorter than 5 minutes (green under 25%, amber to 50%, red above).</p></div>`;
  }
  async _metricsLoad() {
    if (this._metricsBusy) return;
    this._metricsBusy = true;
    try {
      this._metrics = await this._hass.callWS({ type: "room_climate/metrics", days: 7 });
      this._metricsAt = Date.now();
      if (!this._sel && !this._modal && this._config.page !== "openings") this._panel();
    } catch (e) { /* keep the old numbers */ } finally { this._metricsBusy = false; }
  }


  // ---- the mixing board: what tracking error can each room get, and what does favouring one room cost the rest? ----
  _openBalance() {
    this._closeSchedule();
    const m = this._modal = document.createElement("div");
    m.className = "rc-modal";
    m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="Balance">
      <header><h3>Balance: who can be tracked how well</h3><button data-x="close" aria-label="Close">✕</button></header>
      <div class="rc-body" data-slot="bal"><p class="rc-sub">Working it out…</p></div>
      <footer><button data-x="reset">Reset sliders</button><button data-x="close" class="on">Close</button></footer></div>`;
    document.body.append(m);
    this._bal = { hours: 8, mult: {}, block: -1, linked: true, data: null, seq: 0, timer: null };
    m.addEventListener("click", e => {
      const b = e.target.closest("[data-x],[data-bh],[data-bb],[data-bl]");
      if (e.target.classList.contains("rc-modal") || (b && b.dataset.x === "close")) { this._closeSchedule(); this._render(); return; }
      if (!b) return;
      if (b.dataset.x === "reset") { this._bal.mult = {}; this._balCall(); return; }
      if (b.dataset.bh) { this._bal.hours = +b.dataset.bh; this._bal.block = -1; this._balCall(); return; }
      if (b.dataset.bb != null) { this._bal.block = +b.dataset.bb; this._balDraw(); return; }
      if (b.dataset.bl) { this._bal.linked = !this._bal.linked; this._balDraw(); return; }
    });
    m.addEventListener("input", e => {
      const r = e.target.closest("input[data-room]"); if (!r) return;
      const B = this._bal, id = r.dataset.room, v = +r.value;           // slider value: log2 of the multiplier
      const old = Math.log2(B.mult[id] || 1), d = v - old;
      B.mult[id] = Math.pow(2, v);
      if (B.linked && B.data) {                                           // zero-sum: what one room gains the others give up
        const others = Object.keys(B.data.rooms).filter(k => k !== id);
        others.forEach(k => { const c = Math.max(-2, Math.min(2, Math.log2(B.mult[k] || 1) - d / others.length)); B.mult[k] = Math.pow(2, c); });
      }
      this._balDraw(true);
      clearTimeout(B.timer); B.timer = setTimeout(() => this._balCall(), 250);
    });
    this._onKey = e => { if (e.key === "Escape") { this._closeSchedule(); this._render(); } };
    document.addEventListener("keydown", this._onKey);
    this._balCall();
  }
  async _balCall() {
    const B = this._bal; if (!B || !this._modal) return;
    const seq = ++B.seq, mult = {};
    for (const [k, v] of Object.entries(B.mult)) if (Math.abs(Math.log2(v)) > 0.02) mult[k] = +v.toFixed(3);
    try {
      const d = await this._hass.callWS({ type: "room_climate/balance", hours: B.hours, ...(Object.keys(mult).length ? { mult } : {}) });
      if (seq !== B.seq || !this._modal) return;
      B.data = d; this._balDraw();
    } catch (e) {
      const el = this._modal && this._modal.querySelector('[data-slot="bal"]');
      if (el && seq === B.seq) el.innerHTML = `<p class="rc-sub">Not ready: ${String(e.message || e).replace(/[<&]/g, "")}</p>`;
    }
  }
  _balDraw(keepSliders = false) {
    const B = this._bal, el = this._modal && this._modal.querySelector('[data-slot="bal"]'); if (!B || !el || !B.data) return;
    const d = B.data, blk = B.block >= 0 ? d.blocks[B.block] : null;
    const fmt = iso => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }).replace(":00", "").replace(" ", "").toLowerCase();
    const rooms = Object.entries(d.rooms);
    const val = (rid, r) => { const src = blk ? blk.rooms[rid] : null; return { rms: src ? src.rms : r.rms, allowed: src ? src.allowed : r.allowed, weight: src ? src.weight : r.weight }; };
    const cust = !!d.custom_house_error;
    const scale = Math.max(2.5, ...rooms.map(([id, r]) => Math.max(val(id, r).rms, cust ? (r.custom || {}).rms || 0 : 0)));
    if (keepSliders) {   // while dragging, only move the other sliders and their labels
      rooms.forEach(([id]) => {
        const s = el.querySelector(`input[data-room="${id}"]`); if (s && document.activeElement !== s) s.value = Math.log2(B.mult[id] || 1);
        const l = el.querySelector(`[data-mx="${id}"]`); if (l) l.textContent = "×" + (B.mult[id] || 1).toFixed(2).replace(/\.?0+$/, "");
      });
      return;
    }
    const chip = (attr, v, on, txt) => `<button ${attr}="${v}" class="${on ? "on" : ""}" style="min-height:40px">${txt}</button>`;
    const tl = [chip("data-bb", -1, B.block < 0, "All")].concat(d.blocks.map((b, i) => chip("data-bb", i, B.block === i, `${fmt(b.from)}–${fmt(b.to)}`))).join("");
    const hs = [8, 24].map(h => chip("data-bh", h, B.hours === h, h + " h")).join("");
    const rows = rooms.map(([id, r]) => {
      const v = val(id, r), c = cust ? r.custom : null, rms = c ? (blk ? ((blk.rooms[id] || {}).rms ?? c.rms) : c.rms) : v.rms;
      const col = x => x <= v.allowed ? "#3de0a5" : x <= 2 * v.allowed ? "#ffd166" : "#ff7a45";
      const mx = B.mult[id] || 1;
      return `<div class="rc-bal-row"><div class="rc-bal-head"><b>${r.name}</b>
          <span class="rc-sub" style="margin:0">weight ${+v.weight.toFixed(2)} · allowed ±${v.allowed}° · <span data-mx="${id}">×${mx.toFixed(2).replace(/\.?0+$/, "")}</span></span></div>
        <input type="range" min="-2" max="2" step="0.05" value="${Math.log2(mx)}" data-room="${id}" aria-label="${r.name} importance">
        <div class="rc-barbox"><i style="width:${Math.min(100, 100 * rms / scale)}%;background:${col(rms)}"></i><u style="left:${100 * v.allowed / scale}%" title="allowed"></u></div>
        <div class="rc-sub" style="margin:4px 0 0">predicted <b style="color:${col(rms)}">${rms.toFixed(2)}°</b>${c ? ` <span>(was ${v.rms.toFixed(2)}°)</span>` : ""}
          <span style="opacity:.7"> · physics limit ${(r.bound ?? r.rms).toFixed(2)}°</span></div></div>`;
    }).join("");
    const base = blk ? blk.house_error : d.house_error;
    el.innerHTML = `<div class="rc-chips" style="margin:0 0 6px">${hs}</div><div class="rc-chips" style="margin:0 0 6px">${tl}</div>
      <div class="rc-bal-sum"><span>House error</span><b>${base.toFixed(2)}°${cust ? ` → <span style="color:${d.custom_house_error > d.house_error + 0.03 ? "#ff7a45" : "#3de0a5"}">${d.custom_house_error.toFixed(2)}°</span>` : ""}</b></div>
      <p class="rc-sub" style="margin:0 0 6px">${d.mode === "cool" ? "Cooling" : "Heating"} plan for ${B.hours} h from now. The best the house can do for the schedule's targets and weights; slide a room's importance up and the others give way.</p>
      <div class="rc-chips" style="margin:0 0 4px"><button data-bl="1" class="${B.linked ? "on" : ""}" style="min-height:40px">Zero-sum: ${B.linked ? "on" : "off"}</button></div>
      ${rows}
      <p class="rc-sub" style="margin:10px 0 0;font-size:.85em">${d.calibrated ? `Scaled to how this house has really performed (${d.cal_windows} windows from the last days). ` : "Not yet scaled to the real house: these are the model's limits. "}White tick: the error the weight allows. Green: within it. Predictions assume the model is right and units can modulate smoothly.</p>`;
  }

  _openDiag() {
    this._closeSchedule();
    const m = this._modal = document.createElement("div");
    m.className = "rc-modal";
    m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="Diagnostics">
      <header><h3>Diagnostics</h3><button data-x="close" aria-label="Close">✕</button></header>
      <div class="rc-body" data-slot="diag"></div>
      <footer><button data-x="close" class="on">Close</button></footer></div>`;
    document.body.append(m);
    this._diag = true;
    m.addEventListener("click", e => {
      const c = e.target.closest('[data-act="ctl"]');
      if (c) { this._setControl(c.dataset.u, c.dataset.c); return; }
      const b = e.target.closest("[data-x],[data-room]");
      if (!b && !e.target.classList.contains("rc-modal")) return;
      const id = b && b.dataset.room;
      this._closeSchedule();
      if (id) {  // a room row: jump to that room
        this._sel = id; this._holdTemp = null;
        const r = this._data.rooms.find(x => x.id === id); if (r) this._floor = r.floor || 1;
      }
      this._render();
    });
    this._onKey = e => { if (e.key === "Escape") { this._closeSchedule(); this._render(); } };
    document.addEventListener("keydown", this._onKey);
    this._diagUpdate();
  }
  // A minisplit's panel (admin): what it is doing, its own sensors and telemetry, who is driving it.
  _openUnit(uid) {
    this._closeSchedule();
    const m = this._modal = document.createElement("div");
    m.className = "rc-modal";
    const ud = (this._data.units || []).find(x => x.id === uid) || {};
    m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="${ud.name || uid}">
      <header><h3>${ud.name || uid}</h3><button data-x="close" aria-label="Close">✕</button></header>
      <div class="rc-body" data-slot="unit"></div><footer><button data-x="close" class="on">Close</button></footer></div>`;
    document.body.append(m);
    this._unitOpen = uid;
    m.addEventListener("click", e => {
      const c = e.target.closest('[data-act="ctl"]');
      if (c) { this._setControl(c.dataset.u, c.dataset.c).then(() => this._unitUpdate()); return; }
      if (e.target.closest("[data-x]") || e.target.classList.contains("rc-modal")) { this._unitOpen = null; this._closeSchedule(); this._render(); }
    });
    this._unitUpdate();
  }
  _unitUpdate() {
    const el = this._modal && this._modal.querySelector('[data-slot="unit"]'); if (!el || !this._unitOpen) return;
    const d = this._data, uid = this._unitOpen, ud = (d.units || []).find(x => x.id === uid) || {}, ul = (d.units_live || {})[uid] || {};
    const g = ((d.unit_diag || {})[uid]) || {}, sn = g.sensors || {};
    const f1 = v => v == null || v === "" ? "—" : isNaN(+v) ? v : (+v).toFixed(1).replace(/\.0$/, "");
    const val = k => sn[k] ? `${sn[k].state}${sn[k].unit && !isNaN(+sn[k].state) ? " " + sn[k].unit : ""}` : "—";
    const rooms = (d.rooms || []).filter(r => r.unit === uid);
    const serves = rooms.map(r => { const l = (d.live || {})[r.id] || {}; return `${r.name} ${l.temp == null ? "—" : l.temp.toFixed(1) + "°"} (→ ${l.target ?? "—"}°)`; }).join(" · ") || "—";
    const room0 = rooms.length ? ((d.live || {})[rooms[0].id] || {}).temp : null;
    const gap = g.unit_temp != null && room0 != null ? g.unit_temp - room0 : null;
    const ctlMap = { room_climate: ["Room Climate", "rc"], model: ["Model (joint planner)", "md"], thermostat: ["Its own thermostat", ""] };
    const [ctlName, ctlCls] = ctlMap[ul.control] || [ul.control || "—", ""];
    const err = sn.error_code ? sn.error_code.state : null, errBad = err && !/no error/i.test(err);
    const feed = sn.use_remote_temperature ? sn.use_remote_temperature.state : null;
    const row = (k, v, cls) => `<tr><td>${k}</td><td class="${cls || ""}"><b>${v}</b></td></tr>`;
    const hand = ["room_climate", "model", "thermostat"].map(c => `<button data-act="ctl" data-u="${uid}" data-c="${c}" class="${ul.control === c ? "on" : ""}" style="min-height:40px">${(ctlMap[c] || [c])[0].replace(" (joint planner)", "")}</button>`).join("");
    el.innerHTML = `<div class="rc-chips" style="margin-bottom:8px">${hand}</div>
      <table class="rc-tbl" style="font-size:.95em">
      ${row("Controlled by", `<span class="rc-ctl ${ctlCls}">${ctlName}</span>`)}
      ${row("Mode / action", `${g.hvac ?? "—"} · ${g.action ?? "idle"}`)}
      ${row("Setpoint", `${f1(g.setpoint)}°${g.wants && g.wants.setpoint != null && Math.abs((g.wants.setpoint) - g.setpoint) > .6 ? ` · wanted ${f1(g.wants.setpoint)}°` : ""}`)}
      ${row("Fan / vane", `${g.fan ?? "—"} · ${sn.vertical_vane ? sn.vertical_vane.state : g.swing ?? "—"}`)}
      ${row("Its own sensor", feed === "on" ? `${f1(g.unit_temp)}° <small>(echoes the room sensor: it is fed the H5100)</small>` : `${f1(g.unit_temp)}° ${gap == null ? "" : `<small>(${gap > 0 ? "+" : ""}${gap.toFixed(1)}° vs the room)</small>`}`)}
      ${row("Serves", serves)}
      ${row("Room sensor fed to the unit", feed == null ? "—" : feed === "on" ? "yes (remote temperature)" : "no: it uses its own inlet sensor")}
      ${row("Compressor", val("compressor_frequency"))}
      ${row("Input power", val("input_power"))}
      ${row("Stage / sub-mode", `${val("stage")} · ${val("sub_mode")}`)}
      ${row("Outdoor unit air", val("outdoor_unit_air_temperature"))}
      ${row("Error code", err == null ? "—" : err, errBad ? "bad" : "ok")}
      ${row("Wi-Fi signal", val("signal_db"))}
      ${g.wants && g.wants.reason ? row("Room Climate says", `<small>${String(g.wants.reason).replace(/[<&]/g, "")}</small>`) : ""}</table>
      <p class="rc-sub" style="margin-top:10px">Telemetry comes from the unit's ESPHome device. Updates every 15 s.</p>`;
  }

  _diagUpdate() {
    const el = this._modal && this._modal.querySelector('[data-slot="diag"]');
    if (el) el.innerHTML = this._diagHtml();
  }

  _diagHtml() {
    const d = this._data, units = d.units || [], ul = d.units_live || {}, db = (d.settings_effective || {}).deadband ?? 1;
    const RANGE = 3;  // gauges span +/- 3 F around target
    const cls = dl => dl == null ? "" : dl > db ? "hot" : dl < -db ? "cold" : "ok";
    const gauge = v => `<div class="rc-g"><span class="band" style="width:${db / RANGE * 100}%"></span><span class="tick"></span>
      ${v == null ? "" : `<i class="${cls(v)}" style="left:${50 + 50 * clamp(v / RANGE, -1, 1)}%"></i>`}</div>`;
    const isOn = u => { const a = (ul[u.id] || {}).actual; return a ? ["heat", "cool", "heat_cool", "auto", "dry", "fan_only"].includes(a.state) : (ul[u.id] || {}).mode !== "off"; };
    const running = units.filter(isOn).length;
    const short = u => (u.name || u.id).replace(/ (air handler|minisplit)$/i, "");
    const tiles = units.map(u => {
      const x = ul[u.id]; if (!x) return "";
      const { cls, big, actual, wantTxt, same, a, ours, badge, hand, wantLbl } = this._unitStatus(x);
      return `<div class="rc-tile ${cls}"><div class="nm">${short(u)}</div>${badge}<div class="big">${big}</div>${gauge(x.error)}
        <div class="why"><b>Actual</b> · ${actual}</div>
        <div class="why" style="${ours && a && !same ? "color:#ffd166" : ""}"><b>${wantLbl}</b> · ${wantTxt}${x.reason ? ` · ${x.reason}` : ""}${ours && a ? (same ? " ✓ in sync" : " ⚠ differs") : ""}</div>
        ${hand(u.id)}</div>`;
    }).join("");
    const rows = units.flatMap(u => ((ul[u.id] || {}).rooms || []).map(r => ({ ...r, drv: ul[u.id].rooms.length > 1 && ul[u.id].driver === r.id })))
      .sort((a, b) => b.priority - a.priority || a.name.localeCompare(b.name))
      .map(r => `<button class="rc-rm" data-room="${r.id}"><span class="nm">${r.name}${r.drv ? `<span class="star" title="Driving its unit">★</span>` : ""}
          ${pipsHtml(r.priority)}</span>
        ${gauge(r.delta)}<span class="t">${r.temp == null ? "—" : r.temp.toFixed(1) + "°"}</span></button>`).join("");
    const monRooms = d.rooms.filter(r => !r.unit);
    const mon = monRooms.map(r => { const l = (d.live || {})[r.id] || {};
      const dup = monRooms.some(o => o !== r && o.name === r.name);  // disambiguate e.g. two baths
      return `<button data-room="${r.id}">${r.name}${dup ? ` · ${this._floorName(r.floor || 1)}` : ""}<b>${l.temp == null ? "—" : l.temp.toFixed(0) + "°"}</b></button>`; }).join("");
    const ctlN = units.filter(u => isOurs((ul[u.id] || {}).control)).length;
    return `<p class="rc-sub" style="margin:0 0 6px">Room Climate controls <b>${ctlN} of ${units.length}</b> units${ctlN < units.length ? " · the rest run on their own thermostats" : ""}</p>
      ${d.house && d.house.mode ? `<p class="rc-sub" style="margin:0 0 4px">House mode: <b>${d.house.mode}</b> · ${d.house.reason || ""}</p>` : ""}
      <p class="rc-sub" style="margin:0">${running} of ${units.length} units running</p>
      <div class="rc-units">${tiles}</div>
      <div class="rc-sect"><h4>Rooms · by weight</h4>
        ${this._scoreLine()}
        <div class="rc-rows">${rows}</div>
        <div class="rc-legend"><span>▼ colder than target</span><span>on target</span><span>warmer ▲</span></div></div>
      ${mon ? `<div class="rc-sect"><h4>Monitor only</h4><div class="rc-chips2">${mon}</div></div>` : ""}`;
  }

  /* ---------- model page (modal): the model-based controller in "would do" mode, and how well the model predicts ---------- */
  _openModel() {
    this._closeSchedule();
    const m = this._modal = document.createElement("div");
    m.className = "rc-modal";
    m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="Model">
      <header><h3>Model</h3><button data-x="close" aria-label="Close">✕</button></header>
      <div class="rc-body" data-slot="model"><p class="rc-sub">Loading…</p></div>
      <footer><button data-mx="refresh">Refresh</button><button data-x="close" class="on">Close</button></footer></div>`;
    document.body.append(m);
    this._mOpen = true;
    m.addEventListener("click", e => {
      const b = e.target.closest("[data-x],[data-mx]");
      if (!b && !e.target.classList.contains("rc-modal")) return;
      if (b && b.dataset.mx === "refresh") { this._modelLoad(); return; }
      if (b && b.dataset.mx === "fit") { this._modelFit(); return; }
      if (b && b.dataset.mx === "room") { this._mRoom = b.dataset.r; this._modelUpdate(); return; }
      if (b && b.dataset.mx === "unit") { this._mUnit = b.dataset.u; this._modelUpdate(); return; }
      if (b && b.dataset.mx === "range") { this._mHours = +b.dataset.h; this._modelLoad(); return; }
      if (b && b.dataset.mx === "hz") { this._mHz = b.dataset.k; this._modelUpdate(); return; }
      if (b && b.dataset.mx === "show") {  // optional chart lines, off unless asked for
        const sh = this._mShow || (this._mShow = new Set(["plan"])), k = b.dataset.k;
        sh.has(k) ? sh.delete(k) : sh.add(k);
        this._modelUpdate(); return;
      }
      this._closeSchedule(); this._render();
    });
    this._onKey = e => { if (e.key === "Escape") { this._closeSchedule(); this._render(); } };
    document.addEventListener("keydown", this._onKey);
    this._mTimer = setInterval(() => this._modelLoad(), 30000);
    this._modelLoad();
  }
  async _modelLoad() {
    try {
      const [d, h] = await Promise.all([this._hass.callWS({ type: "room_climate/model" }),
        this._hass.callWS({ type: "room_climate/model_history", hours: this._mHours || 24 })]);
      this._mData = d; this._mHist = h; this._modelUpdate();
    } catch (e) { this._fail("model", e); }
  }
  async _modelFit() {
    try {
      await this._hass.callWS({ type: "room_climate/fit_model" });
      // A fit takes seconds: check every 2 s until it's done instead of waiting for the 30 s refresh.
      for (let i = 0; i < 90 && this._mOpen; i++) {
        await new Promise(r => setTimeout(r, i ? 2000 : 500));
        await this._modelLoad();
        if (this._mData && this._mData.fit && !this._mData.fit.running) break;
      }
    } catch (e) { this._fail("fit_model", e); }
  }
  _modelUpdate() {
    const el = this._modal && this._mOpen && this._modal.querySelector('[data-slot="model"]');
    if (el && this._mData) el.innerHTML = this._modelHtml(this._mData);
  }

  _modelHtml(d) {
    const m = d.model, meta = (m && m.meta) || {}, sh = d.shadow || {}, plan = sh.plan, fitS = d.fit || {};
    const name = id => ((d.targets || {})[id] || {}).name || (d.today[id] || {}).name || id;
    const f1 = v => v == null ? "—" : (+v).toFixed(1);
    const when = iso => iso ? new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "—";
    // 1. status
    const badge = !m ? `<span class="rc-badge warn">No model yet</span>`
      : meta.usable ? `<span class="rc-badge ok">Model usable</span>`
      : `<span class="rc-badge warn">Still learning: doesn't yet beat "nothing changes"</span>`;
    const status = `<div class="rc-sect"><h4>Status</h4>
      <p style="margin:6px 0">${badge}</p>
      <p class="rc-sub" style="margin:4px 0">${m ? `Fitted ${when(meta.fitted)} on ${meta.rows || 0} minutes of log (${when(meta.from)} – ${when(meta.to)}).`
        : "The first fit runs a few minutes after Home Assistant starts, then every night at 3:40."}
        ${fitS.running ? " <b>Fitting now…</b>" : fitS.seconds != null ? ` Last fit took ${fitS.seconds} s.` : ""}${fitS.error ? ` <span style="color:#ffd166">Last fit: ${fitS.error}</span>` : ""}
        ${sh.error ? ` <span style="color:#ff7a45">Planner error: ${sh.error}</span>` : ""}</p>
      ${d.ready ? (d.ready.ok ? `<p style="margin:6px 0"><span class="rc-badge ok">Ready to control units</span></p>`
        : `<p class="rc-sub" style="margin:6px 0"><b>Not ready to control units yet:</b></p><ul class="rc-sub" style="margin:0 0 8px 18px;padding:0">${d.ready.why.slice(0, 6).map(w => `<li>${w}</li>`).join("")}${d.ready.why.length > 6 ? `<li>…and ${d.ready.why.length - 6} more</li>` : ""}</ul>`) : ""}
      <button data-mx="fit" ${fitS.running ? "disabled" : ""}>Refit now</button></div>`;
    // 2. would do vs today
    const dec = sh.decision || {};
    // A controller "off" is its idle state (nothing to change; nothing is sent), not the unit switched off.
    const md = (mode, sp, ctl) => mode == null ? "—" : mode === "off" ? (ctl ? "no change" : "off") : `${mode} ${sp == null ? "" : Math.round(sp) + "°"}`;
    // With the outer loop the setpoint follows the room; the target is what the rooms are being brought to.
    const aim = (mode, tgt) => tgt == null || mode == null || mode === "off" ? "" : ` <small>(rooms to ${(+tgt).toFixed(1)}°)</small>`;
    const unitRows = Object.entries(d.today || {}).map(([u, t]) => `<tr><td>${t.name.replace(/ (air handler|minisplit)$/i, "")}</td>
        <td><b>${md((dec[u] || {}).mode, (dec[u] || {}).setpoint, true)}</b>${aim((dec[u] || {}).mode, (dec[u] || {}).target)}</td><td>${md(t.mode, t.setpoint, true)}${aim(t.mode, t.target)}${isOurs(t.control) ? "" : " <small>(thermostat in control)</small>"}</td>
        <td>${md(t.actual_mode, t.actual_setpoint)}</td></tr>`).join("");
    const costs = plan ? Object.entries(plan.by_mode).map(([k, v]) => `${k} ${(+v.cost).toFixed(2)}`).join(" · ") : "";
    const would = `<div class="rc-sect"><h4>Would do vs today</h4>
      ${plan ? `<p class="rc-sub" style="margin:4px 0">Model-based: <b>${sh.house === "off" ? "no change needed" : sh.house}</b>${sh.pending ? ` (confirming ${sh.pending})` : ""} · plan cost ${costs} · ${when(plan.at)}, ${plan.ms} ms.
        Today's controller: <b>${d.house_today === "off" ? "no change needed" : d.house_today}</b>.</p>` : `<p class="rc-sub">No plan yet${m ? " (first one within 5 minutes)" : ": needs a model"}.</p>`}
      <table class="rc-tbl"><tr><th>Unit</th><th>Model would</th><th>Today's controller</th><th>Unit now</th></tr>${unitRows}</table>
      <p class="rc-sub" style="margin:6px 0 0">${this._weatherLine(d)}</p>
      <p class="rc-sub" style="margin:6px 0 0">Comfort leans cool: band ${f1(d.comfort.band_below)}° below to ${f1(d.comfort.band_above)}° above target, running warm costs ${d.comfort.warm_weight}×, heating aims ${d.comfort.aim_offset}° low.</p></div>`;
    // 3. accuracy
    const acc = sh.accuracy || {}, hz = sh.horizons || [30, 60, 120];
    const cell = v => {
      if (!v) return `<td>—</td>`;
      const cls = v.rmse < 0.8 * v.base_rmse ? "ok" : v.rmse < v.base_rmse ? "warn" : "bad";
      return `<td class="${cls}" title="${v.n} predictions · bias ${v.bias > 0 ? "+" : ""}${v.bias}°">${v.rmse.toFixed(2)}° <small>vs ${v.base_rmse.toFixed(2)}°</small></td>`;
    };
    const accRows = Object.keys(acc).sort().map(r => `<tr><td>${name(r)}</td>${hz.map(h => cell(acc[r][String(h)])).join("")}</tr>`).join("");
    const accuracy = `<div class="rc-sect"><h4>Prediction accuracy · last 24 h</h4>
      <p class="rc-sub" style="margin:4px 0">Typical error predicting each room ahead from what the units, weather and sun actually did, vs assuming nothing changes. Green: clearly better; amber: a little; red: worse.</p>
      ${accRows ? `<table class="rc-tbl"><tr><th>Room</th>${hz.map(h => `<th>${h} min</th>`).join("")}</tr>${accRows}</table>` : `<p class="rc-sub">Collecting: the first scores arrive 30 minutes after the model starts tracking.</p>`}</div>`;
    // 4. history charts
    const chart = this._histHtml(this._mHist, name);
    // 5. learned
    let learned = "";
    if (m) {
      const units = Object.keys(m.units || {});
      const rep = meta.report || {}, hold = rep.holdout || {};
      // Sun: overhead, then the walls it learned the sun warms (strongest first), e.g. "0.5 · S 2.9 W 0.4".
      const sunTxt = p => {
        const d = Object.entries(p.sun_dir || {}).filter(([, v]) => v >= 0.05).sort((a, b) => b[1] - a[1])
          .map(([k, v]) => `${k.toUpperCase()} ${v.toFixed(1)}`).join(" ");
        return `${f1(p.solar)}${d ? ` · ${d}` : ""}`;
      };
      const rows = Object.entries(m.rooms).map(([r, p]) => {
        const top = Object.entries(p.coupling || {}).filter(([, c]) => c > 0.005).sort((a, b) => b[1] - a[1]).slice(0, 2)
          .map(([j, c]) => `${name(j)} ${c.toFixed(2)}`).join(", ") || "—";
        const hc = units.map(u => `<td>${f1((p.heat || {})[u])} / ${f1((p.cool || {})[u])}</td>`).join("");
        const h = hold[r] || {};
        const ok = h.model_rmse_F != null && h.no_change_rmse_F != null && h.model_rmse_F < h.no_change_rmse_F;
        return `<tr><td>${name(r)}</td>${hc}<td>${(p.loss || 0).toFixed(3)}</td><td style="white-space:nowrap">${sunTxt(p)}</td><td style="white-space:normal;min-width:9em">${top}</td>
          <td class="${h.model_rmse_F == null ? "" : ok ? "ok" : "bad"}">${h.model_rmse_F == null ? "—" : `${h.model_rmse_F}° vs ${h.no_change_rmse_F}°`}</td></tr>`;
      }).join("");
      const skipped = Object.entries(rep).filter(([, v]) => v && v.skipped).map(([r, v]) => `${name(r)}: ${v.skipped}`).join("; ");
      const fits = (d.fits || []).slice(-7).reverse().map(f => `<tr><td>${when(f.fitted)}</td><td>${f.rows}</td><td class="${f.usable ? "ok" : "warn"}">${f.usable ? "usable" : "learning"}</td></tr>`).join("");
      learned = `<div class="rc-sect"><h4>What the model learned</h4>
        <p class="rc-sub" style="margin:4px 0">°F per hour each unit moves each room at full heat / full cool; loss to outdoors per hour; sun °F/h in full sun (overhead, then by wall: E/S/W); strongest links to other rooms (per hour); and its 2-hour check on held-out data vs "nothing changes".</p>
        <div style="overflow-x:auto"><table class="rc-tbl"><tr><th>Room</th>${units.map(u => `<th>${name(u).replace(/ (air handler|minisplit)$/i, "")}</th>`).join("")}<th>Loss</th><th>Sun</th><th>Links</th><th>2 h check</th></tr>${rows}</table></div>
        ${skipped ? `<p class="rc-sub" style="margin:6px 0 0">Not fitted yet: ${skipped}</p>` : ""}
        ${fits ? `<h4 style="margin-top:12px">Recent fits</h4><table class="rc-tbl"><tr><th>When</th><th>Minutes</th><th></th></tr>${fits}</table>` : ""}</div>`;
    }
    return status + this._plannerHtml() + accuracy + chart + learned;
  }

  // One time-series chart. series: [{pts: [[ms, v]], color, width, dash, dots, step}]; band: [[ms, lo, hi]];
  // strips: [{label, segs: [[ms0, ms1, color]]}] drawn as thin rows above the plot (e.g. heat/cool modes).
  _tsChart({ t0, t1, now, series = [], band = null, line = null, strips = [], marks = [], fmt = v => v.toFixed(0), zero = false, H = 210 }) {
    const W = 640, L = 46, R = 10, B = 22, SH = 11, T = 8 + strips.length * (SH + 3);
    const vals = [];
    series.forEach(sr => sr.pts.forEach(p => { if (p[0] >= t0 && p[0] <= t1 && p[1] != null) vals.push(p[1]); }));
    if (band) band.forEach(p => { if (p[0] >= t0 && p[0] <= t1) vals.push(p[1], p[2]); });
    if (!vals.length) return `<p class="rc-sub">Nothing to plot yet.</p>`;
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (zero) lo = 0;
    const span = Math.max(hi - lo, zero ? 0.5 : 3), pad = span * 0.08;
    lo = zero ? 0 : lo - pad; hi = lo + span + 2 * pad;
    const x = t => L + (W - L - R) * (t - t0) / (t1 - t0), y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
    let g = "";
    const ystep = (hi - lo) / 4;
    for (let k = 0; k <= 4; k++) {
      const v = lo + k * ystep;
      g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="currentColor" stroke-opacity=".08"/>
        <text x="${L - 5}" y="${y(v) + 4}" text-anchor="end" font-size="10" fill="currentColor" fill-opacity=".55">${fmt(v)}</text>`;
    }
    const hrs = (t1 - t0) / 3600e3, tick = hrs <= 9 ? 1 : hrs <= 27 ? 4 : 12;
    const first = Math.ceil(t0 / (tick * 3600e3)) * tick * 3600e3;
    for (let t = first; t <= t1; t += tick * 3600e3) {
      const d = new Date(t), lab = tick >= 12 ? d.toLocaleString([], { weekday: "short", hour: "numeric" }) : d.toLocaleTimeString([], { hour: "numeric" });
      g += `<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}" stroke="currentColor" stroke-opacity=".05"/>
        <text x="${x(t)}" y="${H - 6}" text-anchor="middle" font-size="10" fill="currentColor" fill-opacity=".55">${lab}</text>`;
    }
    let bandSvg = "";
    if (band && band.length > 1) {
      const top = band.map(p => `${x(p[0]).toFixed(1)},${y(p[2]).toFixed(1)}`), bot = band.slice().reverse().map(p => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`);
      bandSvg = `<polygon points="${top.concat(bot).join(" ")}" fill="#3de0a5" fill-opacity=".12"/>` +
        [top, bot].map(e => `<polyline points="${e.join(" ")}" fill="none" stroke="#3de0a5" stroke-opacity=".3" stroke-width="1"/>`).join("");
    }
    const path = (sr) => {
      const p = sr.pts.filter(q => q[0] >= t0 && q[0] <= t1 && q[1] != null), st = tier(sr);
      if (sr.dots) return p.map(([t, v]) => `<circle cx="${x(t).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${sr.r || 2.6}" fill="${st.color}" fill-opacity="${st.op}" style="stroke:${HALO}" stroke-width="1"/>`).join("");
      if (p.length < 2) return "";
      let d = `M${x(p[0][0]).toFixed(1)} ${y(p[0][1]).toFixed(1)}`;
      for (let i = 1; i < p.length; i++) d += sr.step ? `H${x(p[i][0]).toFixed(1)}V${y(p[i][1]).toFixed(1)}` : `L${x(p[i][0]).toFixed(1)} ${y(p[i][1]).toFixed(1)}`;
      const halo = st.halo ? `<path d="${d}" fill="none" style="stroke:${HALO}" stroke-width="${st.w + 3}" stroke-linejoin="round" stroke-linecap="round"/>` : "";
      return halo + `<path d="${d}" fill="none" stroke="${st.color}" stroke-opacity="${st.op}" stroke-width="${st.w}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""} stroke-linejoin="round" stroke-linecap="round"/>`;
    };
    // the measured line goes on top, references underneath
    const order = series.slice().sort((a, b) => TIER_RANK[a.tier || "key"] - TIER_RANK[b.tier || "key"]);
    const strip = strips.map((st, i) => {
      const yy = 6 + i * (SH + 3);
      return `<text x="${L - 5}" y="${yy + SH - 2}" text-anchor="end" font-size="9" fill="currentColor" fill-opacity=".6">${st.label}</text>` +
        st.segs.filter(sg => sg[1] > t0 && sg[0] < t1).map(sg => `<rect x="${x(Math.max(t0, sg[0])).toFixed(1)}" y="${yy}" width="${Math.max(0.5, x(Math.min(t1, sg[1])) - x(Math.max(t0, sg[0]))).toFixed(1)}" height="${SH}" fill="${sg[2]}" fill-opacity=".75"/>`).join("");
    }).join("");
    const nowLine = now >= t0 && now <= t1 ? `<line x1="${x(now)}" x2="${x(now)}" y1="${T}" y2="${H - B}" stroke="currentColor" stroke-opacity=".35"/>
      <text x="${x(now) + 3}" y="${T + 10}" font-size="10" fill="currentColor" fill-opacity=".6">now</text>` : "";
    const hline = line ? `<line x1="${L}" x2="${W - R}" y1="${y(line)}" y2="${y(line)}" stroke="#3de0a5" stroke-opacity=".5" stroke-dasharray="2 4"/>` : "";
    const markSvg = marks.filter(mk => mk.t > t0 && mk.t < t1).map(mk => `<line x1="${x(mk.t)}" x2="${x(mk.t)}" y1="${T}" y2="${H - B}" stroke="#ffd166" stroke-opacity=".55" stroke-dasharray="3 3"/>
      <text x="${x(mk.t) - 4}" y="${T + 10}" text-anchor="end" font-size="9.5" fill="#ffd166" fill-opacity=".85">${mk.left || ""}</text>
      <text x="${x(mk.t) + 4}" y="${T + 10}" font-size="9.5" fill="#ffd166" fill-opacity=".85">${mk.right || ""}</text>`).join("");
    return `<svg class="rc-chart" viewBox="0 0 ${W} ${H}">${strip}${g}${bandSvg}${hline}${markSvg}${nowLine}${order.map(path).join("")}</svg>`;
  }

  // Legend from the same series specs as the chart, with a drawn swatch of each line.
  // items: series specs with a label, or {swatch: "band" | "block", color, label}
  _legend(items) {
    const sw = it => {
      if (it.swatch === "band") return `<rect x="1" y="1" width="22" height="10" fill="#3de0a5" fill-opacity=".18" stroke="#3de0a5" stroke-opacity=".4"/>`;
      if (it.swatch === "block") return `<rect x="4" y="2" width="16" height="8" fill="${it.color}" fill-opacity=".75"/>`;
      const st = tier(it);
      if (it.dots) return `<circle cx="7" cy="6" r="3" fill="${st.color}"/><circle cx="17" cy="6" r="3" fill="${st.color}"/>`;
      return `<line x1="1" x2="23" y1="6" y2="6" stroke="${st.color}" stroke-opacity="${st.op}" stroke-width="${st.w}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""} stroke-linecap="round"/>`;
    };
    return `<div class="rc-legend" style="justify-content:flex-start;gap:6px 14px;flex-wrap:wrap">${items.filter(it => it && it.label).map(it =>
      `<span style="display:inline-flex;align-items:center;gap:5px;${(it.tier || "key") === "main" ? "color:var(--primary-text-color);font-weight:600" : ""}"><svg width="24" height="12" viewBox="0 0 24 12" style="color:var(--primary-text-color)">${sw(it)}</svg>${it.label}</span>`).join("")}</div>`;
  }

  _weatherLine(d) {
    const f = d.forecast, now = d.outdoor_now;
    const t = iso => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    if (!f || f.stale || !(f.next || []).length)
      return `Weather ahead: no fresh forecast, so plans hold today's ${now == null ? "current" : Math.round(now) + "°"} weather for the next 2 hours.`;
    const two = f.next.filter(p => Date.parse(p[0]) <= Date.parse(d.now) + 2 * 3600e3).slice(-1)[0] || f.next[0];
    const cl = c => c == null ? "" : `, ${Math.round(c)}% cloud`;
    const sun = d.sunshine ? ` Sunshine now (NOAA HRRR estimate, every 15 min): ${d.sunshine.ghi} W/m², ${d.sunshine.dni} direct.` : " Sunshine: from the forecast's cloud cover (no HRRR estimate).";
    return `Weather ahead (hourly forecast, ${t(f.at)}): ${now == null ? "—" : Math.round(now) + "°"} now → ${Math.round(two[1])}°${cl(two[2])} by ${t(two[0])}.${sun} Plans and projections use these; learning and scoring use the weather that actually happened.`;
  }

  _histHtml(h, name) {
    if (!h) return "";
    const ms = iso => Date.parse(iso), now = ms(h.now), t0 = now - h.hours * 3600e3, t1 = now + 2 * 3600e3;
    const S = h.samples || [];
    const MODE = { heat: "#ff7a45", cool: "#3fa9ff" };
    const segs = (get) => {  // [[t0, t1, color]] runs of a mode over the samples
      const out = [];
      S.forEach((smp, i) => {
        const md = get(smp), c = MODE[md] || "#667085", ta = ms(smp.t), tb = i + 1 < S.length ? ms(S[i + 1].t) : ta + 300e3;
        if (out.length && out[out.length - 1][2] === c && out[out.length - 1][1] >= ta - 1) out[out.length - 1][1] = tb;
        else out.push([ta, tb, c]);
      });
      return out;
    };
    const ranges = `<div class="rc-seg">${[[6, "6 h"], [24, "24 h"], [72, "3 days"]].map(([v, l]) =>
      `<button data-mx="range" data-h="${v}" class="${(this._mHours || 24) === v ? "on" : ""}">${l}</button>`).join("")}</div>`;
    // rooms with readings in the window
    const rooms = [...new Set(S.flatMap(x => Object.keys(x.r || {})))].sort();
    if (!rooms.includes(this._mRoom)) this._mRoom = rooms.includes("kitchen") ? "kitchen" : rooms[0];
    const rid = this._mRoom, P = (h.points || {})[rid] || {};
    const roomTabs = `<div class="rc-seg">${rooms.map(r => `<button data-mx="room" data-r="${r}" class="${r === rid ? "on" : ""}">${name(r)}</button>`).join("")}</div>`;
    // Each chart shows the essentials; everything else is a toggle (chips), so there are only a few lines at a time.
    const show = this._mShow || (this._mShow = new Set(["plan"]));
    const hz = this._mHz || "120", hzTxt = hz === "60" ? "1 h" : "2 h";
    const chip = (k, label) => `<button data-mx="show" data-k="${k}" class="${show.has(k) ? "on" : ""}">${label}</button>`;
    const chips = items => `<div class="rc-seg rc-chips">${items.map(([k, l]) => chip(k, l)).join("")}</div>`;
    const hzSeg = `<div class="rc-seg rc-chips">${[["60", "1 h ahead"], ["120", "2 h ahead"]].map(([k, l]) =>
      `<button data-mx="hz" data-k="${k}" class="${hz === k ? "on" : ""}">${l}</button>`).join("")}</div>`;
    const lg = items => this._legend(items);
    // 1. temperature: actual and its comfort band, plus what's switched on
    const act = S.filter(x => x.r[rid]).map(x => [ms(x.t), x.r[rid][0]]);
    const band = S.filter(x => x.r[rid] && x.r[rid][1] != null).map(x => [ms(x.t), x.r[rid][1] - h.band[0], x.r[rid][1] + h.band[1]]);
    const proj = ((h.projection || {}).temps || {})[rid] || [], plan = (h.plan || {})[rid] || [];
    const startPt = act.length ? [act[act.length - 1]] : [];
    const BT = ((h.backtest || {}).points || {})[rid] || {};
    const split = (h.backtest || {}).split;
    const tSeries = [{ pts: act, tier: "main", label: "actual" }];
    if (show.has("bt")) tSeries.push({ pts: (BT[hz] || []).map(([t, v]) => [ms(t), v]), color: "#ffb454", label: `latest model over the logged past, ${hzTxt} ahead` });
    if (show.has("pred")) tSeries.push({ pts: (P[hz] || []).map(([t, v]) => [ms(t), v]), color: "#3fa9ff", dots: true, label: `what the model said ${hzTxt} before` });
    if (show.has("stay")) tSeries.push({ pts: startPt.concat(proj.map(([t, v]) => [ms(t), v])), tier: "ref", label: "next 2 h if settings stay" });
    if (show.has("plan")) tSeries.push({ pts: startPt.concat(plan.map(([t, v]) => [ms(t), v])), color: "#3de0a5", dash: "7 4", label: "next 2 h if the model were in charge" });
    const tempChart = this._tsChart({ t0, t1, now, band, fmt: v => v.toFixed(1) + "°",
      marks: split && show.has("bt") ? [{ t: ms(split), left: "trained on ←", right: "→ tested on" }] : [], series: tSeries });
    const needHz = show.has("bt") || show.has("pred");
    // 2. prediction error by hour, at one horizon, against "nothing changes" at the same horizon
    const A = ((h.accuracy || {})[rid] || {})[hz] || [];
    const aSeries = [
      { pts: A.map(([t, , b]) => [ms(t) + 1800e3, b]), tier: "ref", dash: "5 4", label: "assuming nothing changes" },
      { pts: A.map(([t, r]) => [ms(t) + 1800e3, r]), color: "#3fa9ff", width: 2.6, label: "model's typical miss" }];
    const accChart = this._tsChart({ t0, t1: now, now, zero: true, H: 150, fmt: v => v.toFixed(1) + "°",
      series: aSeries.concat([{ pts: aSeries[1].pts, color: "#3fa9ff", dots: true, r: 2.2 }]) });
    // 3. commands per unit: what the unit was set to and its mode; the controllers' commands on request
    const units = Object.keys(h.units || {});
    if (!units.includes(this._mUnit)) this._mUnit = units[0];
    const uid = this._mUnit;
    const unitTabs = `<div class="rc-seg">${units.map(u => `<button data-mx="unit" data-u="${u}" class="${u === uid ? "on" : ""}">${(h.units[u] || u).replace(/ (air handler|minisplit)$/i, "")}</button>`).join("")}</div>`;
    const U = i => S.filter(x => x.u[uid] && x.u[uid][i] != null).map(x => [ms(x.t), x.u[uid][i]]);
    const cSeries = [{ pts: U(1), tier: "main", step: true, label: "setpoint the unit was at" }];
    const cStrips = [{ label: "unit", segs: segs(x => (x.u[uid] || [])[0]) }];
    if (show.has("today")) { cSeries.push({ pts: U(3), color: "#3de0a5", step: true, dash: "6 4", label: "Room Climate's command" }); cStrips.push({ label: "ours", segs: segs(x => (x.u[uid] || [])[2]) }); }
    if (show.has("model")) { cSeries.push({ pts: U(5), color: "#b48cff", step: true, label: "model would set" }); cStrips.push({ label: "model", segs: segs(x => (x.u[uid] || [])[4]) }); }
    const cmdChart = this._tsChart({ t0, t1: now, now, fmt: v => v.toFixed(0) + "°", strips: cStrips, series: cSeries });
    // 4. comfort score
    const C = h.comfort || [];
    const kSeries = [{ pts: C.filter(c => c[1] != null).map(c => [ms(c[0]), c[1]]), tier: "main", label: "actual, over the following 2 h" },
      ...(show.has("mcomfort") ? [{ pts: C.filter(c => c[2] != null).map(c => [ms(c[0]), c[2]]), color: "#b48cff", label: "model's prediction for its own plan" }] : [])];
    const comfortChart = this._tsChart({ t0, t1: now, now, zero: true, H: 150, fmt: v => v.toFixed(1), series: kSeries });
    return `<div class="rc-sect"><h4>History</h4>${ranges}
      <h4 style="margin-top:10px">Temperature · ${name(rid)}</h4>${roomTabs}${tempChart}
      ${lg([tSeries[0], { swatch: "band", label: "comfort band" }, ...tSeries.slice(1)])}
      <p class="rc-sub" style="margin:6px 0 2px">Also show:</p>
      ${chips([["plan", "Model's plan"], ["stay", "If settings stay"], ["pred", "Live predictions"], ["bt", "Backtest"]])}
      ${needHz ? hzSeg : ""}
      <h4 style="margin-top:14px">How far off the model was · ${name(rid)}, ${hzTxt} ahead</h4>${accChart}
      ${lg([aSeries[1], aSeries[0]])}
      <p class="rc-sub" style="margin:2px 0 0">Per hour. Blue under the grey dashes = the model is beating the simple guess.</p>
      ${needHz ? "" : hzSeg}
      <h4 style="margin-top:14px">Unit setpoint and mode</h4>${unitTabs}${cmdChart}
      ${lg([cSeries[0], ...cSeries.slice(1), { swatch: "block", color: "#ff7a45", label: "heat" }, { swatch: "block", color: "#3fa9ff", label: "cool" }, { swatch: "block", color: "#667085", label: "off / idle" }])}
      ${chips([["today", "Room Climate's command"], ["model", "Model would set"]])}
      <h4 style="margin-top:14px">Comfort score (lower is better)</h4>${comfortChart}
      ${lg(kSeries)}
      ${chips([["mcomfort", "Model's predicted score"]])}
      <p class="rc-sub" style="margin:2px 0 0">Priority-weighted misses outside the comfort band, per hour. The line stops 2 h before now, since those hours aren't over yet.</p></div>`;
  }

  /* ---------- schedule editor (modal) ---------- */
  _openSchedule(room, kind = "temp") {
    this._closeSchedule();
    // Both schedules on one chart (temperature on the left axis, weight on the right); one is edited at a time.
    const mk = kk => {
      const k = SCHED_KINDS[kk];
      const days = DAYS.map((_, d) => (room[k.key] || []).filter(e => e.days.includes(d))
        .map(e => ({ m: toMin(e.start), t: k.enc ? k.enc(e[k.field]) : e[k.field] })).sort((a, b) => a.m - b.m));
      // Every day gets an explicit 12:00 AM point (fixed in time) so the ends of the curve don't depend on other points.
      // Seeded with the value already in force, so existing behavior is unchanged. A day's end is the next day's start.
      const starts = days.map((_, d) => RoomMapCard._carryFor(days, d, k.def(room)));
      days.forEach((pts, d) => { if (!pts.length || pts[0].m !== 0) pts.unshift({ m: 0, t: starts[d] }); });
      return { k, days };
    };
    const sets = { temp: mk("temp"), prio: mk("prio") };
    this._ed = { room, sets, cur: kind, k: sets[kind].k, days: sets[kind].days, day: todayIdx(), sel: null, selEnd: false, drag: false,
                 orig: { temp: JSON.stringify(sets.temp.days), prio: JSON.stringify(sets.prio.days) } };
    const m = this._modal = document.createElement("div");
    m.className = "rc-modal";
    m.innerHTML = `<style>${CSS}</style><div class="rc-sheet" role="dialog" aria-label="Schedule">
      <header><h3>Schedule · ${room.name}</h3><button data-x="cancel" aria-label="Close">✕</button></header>
      <div class="rc-body">
        <div class="rc-seg" data-slot="series" style="margin-bottom:6px"></div>
        <div class="rc-seg" data-slot="days"></div>
        <svg class="rc-chart" viewBox="0 0 640 320"></svg>
        <div data-slot="readout"></div>
        <div class="rc-sect"><h4>Copy this day to</h4><div class="rc-chips" style="margin:8px 0">
          <button data-x="copy" data-to="weekdays">Weekdays</button><button data-x="copy" data-to="weekends">Weekends</button>
          <button data-x="copy" data-to="all">All days</button></div></div>
      </div>
      <footer><button data-x="cancel">Cancel</button><button data-x="save" class="on">Save</button></footer></div>`;
    document.body.append(m);
    m.addEventListener("click", e => this._edClick(e));
    const svg = m.querySelector("svg");
    svg.addEventListener("pointerdown", e => this._edDown(e, svg));
    svg.addEventListener("pointermove", e => this._edMove(e, svg));
    svg.addEventListener("pointerup", () => { this._ed.drag = false; });
    svg.addEventListener("pointercancel", () => { this._ed.drag = false; });
    this._onKey = e => { if (e.key === "Escape") this._closeEd(); };
    document.addEventListener("keydown", this._onKey);
    this._edRender();
  }
  _closeEd() { this._closeSchedule(); if (this._popup()) this._render(); }  // the room pop-up comes back behind a closed editor
  _closeSchedule() {
    if (this._modal) { this._modal.remove(); this._modal = null; }
    if (this._onKey) { document.removeEventListener("keydown", this._onKey); this._onKey = null; }
    this._ed = null; this._diag = false; this._roomPop = false;
    if (this._mTimer) { clearInterval(this._mTimer); this._mTimer = null; }
    this._mOpen = false;
  }

  // Temperature in force at the start of the edited day: last point of the nearest earlier day that has any.
  static _carryFor(days, day, def) {
    for (let back = 1; back <= 7; back++) {
      const p = days[(day - back + 7) % 7];
      if (p.length) return p[p.length - 1].t;
    }
    return def;
  }
  _carry() { return RoomMapCard._carryFor(this._ed.days, this._ed.day, this._ed.k.def(this._ed.room)); }

  _edRender() {
    const ed = this._ed, m = this._modal; if (!ed) return;
    const k = ed.k, W = 640, H = 320, L = 46, R = 46, T = 14, B = 30;
    const x = mn => L + (W - L - R) * mn / 1440, yk = kk => t => T + (H - T - B) * (1 - (t - kk.lo) / (kk.hi - kk.lo)), y = yk(k);
    const pts = ed.days[ed.day], endP = ed.days[(ed.day + 1) % 7][0];
    const TK = ed.sets.temp.k, WK = ed.sets.prio.k, yT = yk(TK), yW = yk(WK);
    let grid = "";
    for (let t = k.lo; t <= k.hi; t += k.grid)
      grid += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="currentColor" stroke-opacity=".12"/>`;
    for (let t = TK.lo; t <= TK.hi; t += TK.grid)
      grid += `<text x="${L - 8}" y="${yT(t) + 4}" text-anchor="end" font-size="12" fill="${TK.color}" fill-opacity=".85">${TK.fmt(t)}</text>`;
    for (let t = WK.lo; t <= WK.hi; t += WK.grid)
      grid += `<text x="${W - R + 8}" y="${yW(t) + 4}" text-anchor="start" font-size="11" fill="${WK.color}" fill-opacity=".85">${WK.fmt(t)}</text>`;
    ["12a", "3a", "6a", "9a", "12p", "3p", "6p", "9p", "12a"].forEach((l, i) => {
      grid += `<line y1="${T}" y2="${H - B}" x1="${x(i * 180)}" x2="${x(i * 180)}" stroke="currentColor" stroke-opacity=".12"/>
               <text x="${x(i * 180)}" y="${H - 10}" text-anchor="middle" font-size="12" fill="currentColor" fill-opacity=".6">${l}</text>`;
    });
    let line = `M${x(0)} ${y(pts[0].t)}`;
    pts.slice(1).forEach(p => { line += `H${x(p.m)}V${y(p.t)}`; });
    line += `H${x(1440)}V${y(endP.t)}`;  // step to tomorrow's start temp at midnight
    const area = `${line}V${y(k.lo)}H${x(0)}Z`;
    // the series not being edited, faint, on its own axis
    const oc = ed.cur === "temp" ? "prio" : "temp", ok = ed.sets[oc].k, yo = yk(ok), od = ed.sets[oc].days;
    const op = od[ed.day], oe = od[(ed.day + 1) % 7][0];
    let other = `M${x(0)} ${yo(op[0].t)}`;
    op.slice(1).forEach(p => { other += `H${x(p.m)}V${yo(p.t)}`; });
    other += `H${x(1440)}V${yo(oe.t)}`;
    // Start/end handles are squares (vertical-only); interior points are circles.
    const sq = (attr, px, py, on) => `<g ${attr}><circle cx="${px}" cy="${py}" r="26" fill="transparent"/>
        <rect x="${px - (on ? 12 : 10)}" y="${py - (on ? 12 : 10)}" width="${on ? 24 : 20}" height="${on ? 24 : 20}" rx="5"
              fill="${on ? "#3de0a5" : k.color}" stroke="#fff" stroke-width="${on ? 3 : 2}"/></g>`;
    const dots = pts.map((p, i) => {
      const on = !ed.selEnd && p === ed.sel;
      if (p.m === 0) return sq(`data-i="${i}"`, x(0), y(p.t), on);
      return `<g data-i="${i}"><circle cx="${x(p.m)}" cy="${y(p.t)}" r="26" fill="transparent"/>
        <circle cx="${x(p.m)}" cy="${y(p.t)}" r="${on ? 13 : 10}" fill="${on ? "#3de0a5" : k.color}" stroke="#fff" stroke-width="${on ? 3 : 2}"/></g>`;
    }).join("") + sq(`data-end="1"`, x(1440), y(endP.t), ed.selEnd);
    let tip = "";
    if (ed.sel) {
      const tx = clamp(x(ed.selEnd ? 1440 : ed.sel.m), L + 52, W - R - 52), ty = y(ed.sel.t) - 22 < T + 8 ? y(ed.sel.t) + 34 : y(ed.sel.t) - 22;
      tip = `<text x="${tx}" y="${ty}" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">${ed.selEnd ? "End of day" : fmtTime(ed.sel.m)} · ${k.fmt(ed.sel.t)}</text>`;
    }
    m.querySelector("svg").innerHTML = `<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent" data-plot="1"/>
      <g pointer-events="none">${grid}<path d="${other}" fill="none" stroke="${ok.color}" stroke-opacity=".55" stroke-width="2" stroke-dasharray="6 4" stroke-linejoin="round"/>
      <path d="${area}" fill="${k.color}" fill-opacity=".15"/>
      <path d="${line}" fill="none" stroke="${k.color}" stroke-width="3" stroke-linejoin="round"/></g>${dots}<g pointer-events="none">${tip}</g>`;
    m.querySelector('[data-slot="series"]').innerHTML = [["temp", "Temperature"], ["prio", "Weight"]].map(([id, n]) =>
      `<button data-x="series" data-s="${id}" class="${ed.cur === id ? "on" : ""}" style="${ed.cur === id ? "" : `color:${ed.sets[id].k.color}`}">Editing: ${n}</button>`).join("");
    m.querySelector('[data-slot="days"]').innerHTML = DAYS.map((n, d) =>
      `<button data-x="day" data-d="${d}" class="${d === ed.day ? "on" : ""}">${n}</button>`).join("");
    const sel = ed.sel, fixed = sel && (ed.selEnd || sel.m === 0), dis = fixed ? "disabled" : "";
    m.querySelector('[data-slot="readout"]').innerHTML = sel
      ? `<div class="rc-row"><div class="rc-step"><button data-x="t" data-d="-1">−</button><span>${k.fmt(sel.t)}</span><button data-x="t" data-d="1">+</button></div>
           <div class="rc-step"><button data-x="m" data-d="-15" ${dis}>−15m</button><span style="min-width:5.5em">${ed.selEnd ? "End of day" : fmtTime(sel.m)}</span><button data-x="m" data-d="15" ${dis}>+15m</button></div>
           <button data-x="del" ${dis}>Delete</button></div>
         ${fixed ? `<p class="rc-sub" style="margin:0">${ed.selEnd ? `End of day is the start of ${DAYS[(ed.day + 1) % 7]}: only its temperature can change.` : "Start of day: only its temperature can change."}</p>` : ""}`
      : `<p class="rc-sub" style="margin:8px 0">Tap the chart to add a point · drag a point to change its time and temperature.
           ${k.hint}.</p>`;
  }

  _svgPt(e, svg) {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  }
  _fromChart(p) {
    const k = this._ed.k, W = 640, H = 320, L = 46, R = 46, T = 14, B = 30;
    const m = clamp(Math.round((p.x - L) / (W - L - R) * 1440 / 15) * 15, 0, 1425);
    const t = clamp(Math.round(k.lo + (1 - (p.y - T) / (H - T - B)) * (k.hi - k.lo)), k.lo, k.hi);
    return { m, t };
  }
  _edDown(e, svg) {
    const ed = this._ed, pts = ed.days[ed.day];
    const g = e.target.closest("[data-i],[data-end]");
    if (g && g.dataset.end) { ed.sel = ed.days[(ed.day + 1) % 7][0]; ed.selEnd = true; }
    else if (g) { ed.sel = pts[+g.dataset.i]; ed.selEnd = false; }
    else if (e.target.closest("[data-plot]")) {
      const np = this._fromChart(this._svgPt(e, svg));
      ed.selEnd = false;
      if (pts.some(p => p.m === np.m)) { ed.sel = pts.find(p => p.m === np.m); }
      else { pts.push(np); pts.sort((a, b) => a.m - b.m); ed.sel = np; }
    } else return;
    ed.drag = true;
    try { svg.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events in tests */ }
    this._edRender();
  }
  _edMove(e, svg) {
    const ed = this._ed;
    if (!ed.drag || !ed.sel) return;
    const np = this._fromChart(this._svgPt(e, svg)), pts = ed.days[ed.day];
    const fixed = ed.selEnd || ed.sel.m === 0;  // start/end handles only move vertically
    if (!fixed && !pts.some(p => p !== ed.sel && p.m === np.m)) ed.sel.m = np.m;  // never stack two points on one minute
    ed.sel.t = np.t;
    pts.sort((a, b) => a.m - b.m);
    this._edRender();
  }
  _edClick(e) {
    const ed = this._ed;
    if (e.target.classList.contains("rc-modal")) { this._closeEd(); return; }
    const b = e.target.closest("[data-x]"); if (!b) return;
    const pts = ed.days[ed.day], d = +b.dataset.d;
    switch (b.dataset.x) {
      case "cancel": this._closeEd(); return;
      case "save": {
        const body = {};  // only the schedules that were actually edited
        for (const id of ["temp", "prio"]) {
          const st = ed.sets[id];
          if (JSON.stringify(st.days) !== ed.orig[id]) body[st.k.key] = this._toSchedule(st.days, st.k.field, st.k.dec);
        }
        this._closeSchedule();
        if (Object.keys(body).length) this._set(body); else if (this._popup()) this._render();
        return;
      }
      case "series": ed.cur = b.dataset.s; ed.k = ed.sets[ed.cur].k; ed.days = ed.sets[ed.cur].days; ed.sel = null; ed.selEnd = false; break;
      case "day": ed.day = d; ed.sel = null; ed.selEnd = false; break;
      case "t": ed.sel.t = clamp(ed.sel.t + d, ed.k.lo, ed.k.hi); break;
      case "m": {
        if (ed.selEnd || ed.sel.m === 0) break;
        const nm = clamp(ed.sel.m + d, 0, 1425);
        if (!pts.some(p => p !== ed.sel && p.m === nm)) ed.sel.m = nm;
        pts.sort((a, b) => a.m - b.m); break;
      }
      case "del":
        if (ed.selEnd || ed.sel.m === 0) break;
        pts.splice(pts.indexOf(ed.sel), 1); ed.sel = null; break;
      case "copy": {
        const to = { weekdays: [0, 1, 2, 3, 4], weekends: [5, 6], all: [0, 1, 2, 3, 4, 5, 6] }[b.dataset.to];
        to.filter(t => t !== ed.day).forEach(t => { ed.days[t] = pts.map(p => ({ ...p })); });
        ed.sel = null; ed.selEnd = false;  // the end handle may have just been replaced
        break;
      }
    }
    this._edRender();
  }

  // Per-day point lists -> schedule entries, merging days that share an identical (time, value) point.
  // The whole-house tracking error: sqrt(Σ w·e² / Σ w), and the room that contributes most of it.
  _scoreLine() {
    const sc = (this._data || {}).score;
    if (!sc) return "";
    const top = [...sc.rooms].sort((a, b) => b.share - a.share)[0];
    const name = id => ((this._data.rooms || []).find(r => r.id === id) || {}).name || id;
    return `<p class="rc-sub" style="margin:0 0 6px" title="Weighted RMS of (reading − target) over rooms with a unit">House error <b>${sc.weighted_rms_F}°</b>${top ? ` · most from ${name(top.id)} (${Math.round(top.share * 100)}%, ${top.error_F > 0 ? "+" : ""}${top.error_F}° vs ±${top.allowable_F}° allowed)` : ""}</p>`;
  }
  _toSchedule(days, field = "temp", dec = null) {
    const by = new Map();
    days.forEach((pts, d) => pts.forEach(p => {
      const key = `${p.m}|${p.t}`;
      if (!by.has(key)) by.set(key, { days: [], start: toHHMM(p.m), [field]: dec ? dec(p.t) : p.t });
      by.get(key).days.push(d);
    }));
    return [...by.values()].sort((a, b) => toMin(a.start) - toMin(b.start));
  }
}
// Any render/click handler that throws is caught and reported rather than leaving the card blank.
["_render", "_click", "_panel", "_edRender", "_diagUpdate", "_modelUpdate"].forEach(m => {
  const f = RoomMapCard.prototype[m];
  if (typeof f === "function") RoomMapCard.prototype[m] = function (...a) { try { return f.apply(this, a); } catch (e) { this._fail(m, e); } };
});
// The load probe may re-import this file if the first load stalled, so registering twice must be harmless.
if (!customElements.get("room-map-card")) {
  customElements.define("room-map-card", RoomMapCard);
  window.customCards = (window.customCards || []).concat([{ type: "room-map-card", name: "Room map card" }]);
}
