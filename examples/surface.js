// WebGL2 renderer for the {3,7} surface in SURFACE (ring6_data.js). Used by ring6_viewer.html and boundary_racing.html.
// Triangles are depth tested, so sheets hide each other correctly and never appear to intersect.
class SurfaceView {
  constructor(canvas, colors) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: true});
    if (!gl) throw new Error('This page needs WebGL2.');
    this.rot = [1, 0, 0, 0, 1, 0, 0, 0, 1];   // row-major view rotation
    this.zoom = 1;
    this.cut = 1e3;                           // anything nearer the viewer than this depth is sliced away
    this.alpha = 1;
    this.edge = 0.75;
    this.shown = Array(SURFACE.rings + 1).fill(true);
    const {pos, faces, start} = SURFACE;
    const ringOf = v => { let k = 0; while (v >= start[k + 1]) k++; return k; };
    this.nf = faces.length / 3;
    this.faceRing = new Uint8Array(this.nf);
    this.cen = new Float32Array(this.nf * 3);
    const buf = new Float32Array(this.nf * 3 * 9);   // position, normal, corner
    for (let f = 0; f < this.nf; f++) {
      const c = [0, 1, 2].map(i => faces[3 * f + i]), p = c.map(v => pos.slice(3 * v, 3 * v + 3));
      this.faceRing[f] = Math.max(...c.map(ringOf));
      const u = p[1].map((x, i) => x - p[0][i]), w = p[2].map((x, i) => x - p[0][i]);
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const l = Math.hypot(...n);
      for (let i = 0; i < 3; i++) {
        buf.set([...p[i], ...n.map(x => x / l), +(i === 0), +(i === 1), +(i === 2)], (3 * f + i) * 9);
        this.cen[3 * f + i] = (p[0][i] + p[1][i] + p[2][i]) / 3;
      }
    }
    const common = `#version 300 es
      precision highp float;
      uniform mat3 rot; uniform vec2 scale; uniform float dist;
      vec4 project(vec3 v) {            // v in view space, camera on +z at distance dist
        float w = dist - v.z, n = dist - 8., f = dist + 8.;
        return vec4(v.xy * scale * dist, (w * (f + n) - 2. * f * n) / (f - n), w);
      }`;
    this.tri = this.program(common + `
      layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 b;
      layout(location=3) in vec3 color;
      out vec3 vn, vb, vp; flat out vec3 col;
      void main() { vp = rot * p; vn = rot * n; vb = b; col = color; gl_Position = project(vp); }`,
      `#version 300 es
      precision highp float;
      in vec3 vn, vb, vp; flat in vec3 col; out vec4 o;
      uniform float cut, alpha, edge, dist, fog; uniform vec3 back;
      void main() {
        if (vp.z > cut) discard;
        vec3 n = normalize(vn), eye = normalize(vec3(0, 0, dist) - vp);
        if (dot(n, eye) < 0.) n = -n;                       // both sides are lit
        float d = .64 + .4 * max(0., dot(n, normalize(vec3(-.4, .7, .8)))) + .12 * max(0., dot(n, normalize(vec3(.8, -.3, .3))));
        vec3 w = vb / fwidth(vb); float e = min(w.x, min(w.y, w.z));
        vec3 c = mix(col * d, col * .16, edge * (1. - smoothstep(.4, 1.4, e)));
        c = mix(c, back, fog * clamp((5. - vp.z) / 10., 0., 1.));   // farther sheets fade
        o = vec4(c * alpha, alpha);
      }`);
    this.dot = this.program(common + `
      layout(location=0) in vec4 p; layout(location=1) in vec4 c;   // position + size, colour
      out vec4 col; uniform float px, lift;
      void main() { vec3 v = rot * p.xyz; col = c; v.z += lift; gl_Position = project(v);
        gl_PointSize = p.w * px * dist / (dist - v.z); }`,
      `#version 300 es
      precision highp float; in vec4 col; out vec4 o; uniform float glow;
      void main() { float r = length(gl_PointCoord * 2. - 1.);
        float a = glow > .5 ? pow(max(0., 1. - r), 2.) : 1. - smoothstep(.8, 1., r);
        vec3 c = glow > .5 ? col.rgb : mix(col.rgb, vec3(1), .45 * (1. - smoothstep(0., .6, r)));
        a *= col.a; if (a < .003) discard; o = vec4(c * a, a); }`);
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
    for (let i = 0; i < 3; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 36, 12 * i); }
    this.colBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
    this.idx = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idx);
    this.dotVao = gl.createVertexArray(); gl.bindVertexArray(this.dotVao);
    this.dotBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuf);
    for (let i = 0; i < 2; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, 16 * i); }
    gl.bindVertexArray(null);
    this.setColors(colors);
    this.setShown(this.shown);
    this.controls();
  }
  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h));
      gl.attachShader(p, h);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name);
    }
    return {p, u};
  }
  setColors(colors) {           // colors[k] = [r, g, b] in 0..1 for the triangles of ring k
    const gl = this.gl, a = new Float32Array(this.nf * 9);
    for (let f = 0; f < this.nf; f++) for (let i = 0; i < 3; i++) a.set(colors[this.faceRing[f]], 9 * f + 3 * i);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW);
  }
  setShown(shown) {
    this.shown = shown;
    this.list = []; for (let f = 0; f < this.nf; f++) if (shown[this.faceRing[f]]) this.list.push(f);
    this.upload();
  }
  upload() {
    const gl = this.gl, a = new Uint16Array(this.list.length * 3);
    this.list.forEach((f, i) => { a[3 * i] = 3 * f; a[3 * i + 1] = 3 * f + 1; a[3 * i + 2] = 3 * f + 2; });
    gl.bindVertexArray(this.vao); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); gl.bindVertexArray(null);
  }
  turn(dx, dy) {                // rotate about the screen's vertical and horizontal axes
    const c = Math.cos(dx), s = Math.sin(dx), d = Math.cos(dy), t = Math.sin(dy), r = this.rot;
    const q = [c, 0, s, t * s, d, -t * c, -d * s, t, d * c], o = [];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o.push(q[3 * i] * r[j] + q[3 * i + 1] * r[3 + j] + q[3 * i + 2] * r[6 + j]);
    for (let i = 0; i < 3; i++) {    // re-orthonormalise, so rounding never shears the model
      for (let k = 0; k < i; k++) { const h = o[3 * i] * o[3 * k] + o[3 * i + 1] * o[3 * k + 1] + o[3 * i + 2] * o[3 * k + 2];
        for (let j = 0; j < 3; j++) o[3 * i + j] -= h * o[3 * k + j]; }
      const l = Math.hypot(o[3 * i], o[3 * i + 1], o[3 * i + 2]); for (let j = 0; j < 3; j++) o[3 * i + j] /= l;
    }
    this.rot = o; this.changed?.();
  }
  zoomBy(f) { this.zoom = Math.min(8, Math.max(.4, this.zoom * f)); this.changed?.(); }
  controls() {                  // drag, wheel, pinch, arrow keys
    const c = this.canvas, at = new Map(); c.style.touchAction = 'none'; c.style.cursor = 'grab'; c.tabIndex = 0;
    c.addEventListener('pointerdown', e => { at.set(e.pointerId, [e.clientX, e.clientY]); c.setPointerCapture(e.pointerId); this.touched?.(); });
    const up = e => at.delete(e.pointerId);
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
    c.addEventListener('pointermove', e => {
      const a = at.get(e.pointerId); if (!a) return;
      const b = [e.clientX, e.clientY];
      if (at.size === 1) this.turn((b[0] - a[0]) * .008, (b[1] - a[1]) * .008);
      else { const [, o] = [...at].find(([id]) => id !== e.pointerId);
        this.zoomBy(Math.hypot(b[0] - o[0], b[1] - o[1]) / (Math.hypot(a[0] - o[0], a[1] - o[1]) || 1)); }
      at.set(e.pointerId, b);
    });
    c.addEventListener('wheel', e => { e.preventDefault(); this.zoomBy(Math.exp(-e.deltaY * (e.deltaMode ? .04 : .0012))); }, {passive: false});
    c.addEventListener('keydown', e => {
      const k = {ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1]}[e.key];
      if (k) this.turn(...k); else if (e.key === '+' || e.key === '=') this.zoomBy(1.1); else if (e.key === '-') this.zoomBy(1 / 1.1); else return;
      e.preventDefault(); this.touched?.();
    });
  }
  screen(p) {                   // model point -> [x, y] in CSS pixels, within the canvas
    const r = this.rot, v = [0, 3, 6].map(i => r[i] * p[0] + r[i + 1] * p[1] + r[i + 2] * p[2]), k = this.px * 26 / (26 - v[2]);
    return [this.canvas.clientWidth / 2 + v[0] * k, this.canvas.clientHeight / 2 - v[1] * k];
  }
  // layers: [{dots, glow}]; dots is a flat array of x, y, z, size, r, g, b, a; glow draws soft discs. hidden: opacity of dots behind a sheet.
  draw({fit = .92, back = [0, 0, 0], fog = 0, layers = [], hidden = .3} = {}) {
    const gl = this.gl, c = this.canvas, dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const dist = 26, px = Math.min(W, H) / 2 * fit / 5.95 * this.zoom;   // pixels per unit length at the centre
    gl.viewport(0, 0, W, H); this.px = px / dpr;
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const set = ({p, u}) => { gl.useProgram(p); gl.uniformMatrix3fv(u.rot, true, this.rot);
      gl.uniform2f(u.scale, 2 * px / W, 2 * px / H); gl.uniform1f(u.dist, dist); return u; };
    if (this.list.length && this.alpha > 0) {
      const r = this.rot;
      if (this.alpha < 1) {     // see-through sheets are drawn far to near
        const z = new Float32Array(this.nf), q = this.cen;
        for (const f of this.list) z[f] = r[6] * q[3 * f] + r[7] * q[3 * f + 1] + r[8] * q[3 * f + 2];
        this.list.sort((a, b) => z[a] - z[b]); this.upload();
      }
      const u = set(this.tri);
      gl.uniform1f(u.cut, this.cut); gl.uniform1f(u.alpha, this.alpha); gl.uniform1f(u.edge, this.edge);
      gl.uniform1f(u.fog, fog); gl.uniform3fv(u.back, back);
      gl.depthMask(this.alpha === 1); gl.bindVertexArray(this.vao);
      gl.drawElements(gl.TRIANGLES, this.list.length * 3, gl.UNSIGNED_SHORT, 0); gl.depthMask(true);
    }
    for (const {dots, glow} of layers) {
      if (!dots.length) continue;
      const u = set(this.dot); gl.uniform1f(u.px, px); gl.uniform1f(u.glow, glow ? 1 : 0); gl.uniform1f(u.lift, .12);
      gl.bindVertexArray(this.dotVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuf); gl.depthMask(false);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dots), gl.DYNAMIC_DRAW); gl.depthFunc(gl.LEQUAL);
      gl.drawArrays(gl.POINTS, 0, dots.length / 8);
      if (hidden > 0) {         // the same dots again, fainter, where a sheet covers them
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dots.map((x, i) => i % 8 === 7 ? x * hidden : x)), gl.DYNAMIC_DRAW);
        gl.depthFunc(gl.GREATER); gl.drawArrays(gl.POINTS, 0, dots.length / 8);
      }
      gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    }
    gl.bindVertexArray(null);
  }
}
