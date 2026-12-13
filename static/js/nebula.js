/* Focal — WebGL Stippled Nebula & High-ISO Night-Photo Grain Background */
(() => {
  const canvas = document.getElementById("nebula-canvas");
  if (!canvas) return;

  const gl =
    canvas.getContext("webgl", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: "low-power",
    }) ||
    canvas.getContext("experimental-webgl", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
    });

  if (!gl) return;

  const VERTEX_SRC = `
    attribute vec2 a_pos;
    void main() {
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }
  `;

  const FRAGMENT_SRC = `
    precision highp float;

    uniform vec2 u_resolution;
    uniform float u_time;

    // Sin-free 2D hash (Dave Hoskins) — artifact-free on Apple Silicon, Intel, AMD, NVIDIA
    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    // 2D Simplex Noise
    vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
    vec2 mod289(vec2 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
    vec3 permute(vec3 x) { return mod289(((x * 34.0) + 1.0) * x); }

    float snoise(vec2 v) {
      const vec4 C = vec4(
        0.211324865405187,
        0.366025403784439,
       -0.577350269189626,
        0.024390243902439
      );
      vec2 i = floor(v + dot(v, C.yy));
      vec2 x0 = v - i + dot(i, C.xx);
      vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
      vec4 x12 = x0.xyxy + C.xxzz;
      x12.xy -= i1;
      i = mod289(i);
      vec3 p = permute(permute(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
      vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), 0.0);
      m = m * m;
      m = m * m;
      vec3 x = 2.0 * fract(p * C.www) - 1.0;
      vec3 h = abs(x) - 0.5;
      vec3 ox = floor(x + 0.5);
      vec3 a0 = x - ox;
      m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h);
      vec3 g;
      g.x = a0.x * x0.x + h.x * x0.y;
      g.yz = a0.yz * x12.xz + h.yz * x12.yw;
      return 130.0 * dot(m, g);
    }

    const mat2 ROT = mat2(0.80, 0.60, -0.60, 0.80);

    float fbm(vec2 p) {
      float f = 0.0;
      float amp = 0.54;
      f += amp * snoise(p);
      p = ROT * p * 2.02 + vec2(1.7, 9.2);
      amp *= 0.50;
      f += amp * snoise(p);
      p = ROT * p * 2.03 + vec2(8.3, 2.8);
      amp *= 0.50;
      f += amp * snoise(p);
      return f * 0.5 + 0.5;
    }

    float organicLobe(vec2 pos, vec2 center, vec2 scale, float radius) {
      vec2 d = (pos - center) / scale;
      float dist = length(d);
      return smoothstep(radius, radius * 0.08, dist);
    }

    void main() {
      vec2 uv = gl_FragCoord.xy / u_resolution;
      float aspect = u_resolution.x / max(u_resolution.y, 1.0);
      vec2 p = (uv - 0.5) * vec2(aspect, 1.0);

      float t = u_time * 0.15;

      // Domain-warped organic fluid distortion
      vec2 q = vec2(
        fbm(p * 1.15 + vec2(t * 0.45, -t * 0.30)),
        fbm(p * 1.15 + vec2(-t * 0.35 + 4.2, t * 0.40 + 1.7))
      );
      vec2 warp = p + 0.58 * (q - 0.5);

      // 2 drifting organic luminous corner clouds ONLY (top-right & bottom-left)
      vec2 c1 = vec2(aspect * 0.45 + 0.07 * sin(t * 0.85), 0.43 + 0.06 * cos(t * 0.65));
      float l1 = organicLobe(warp, c1, vec2(1.05, 0.92), 0.50);

      vec2 c2 = vec2(-aspect * 0.46 + 0.08 * cos(t * 0.75), -0.43 + 0.07 * sin(t * 0.60));
      float l2 = organicLobe(warp, c2, vec2(1.08, 0.92), 0.52);

      float rawField = clamp(l1 + l2, 0.0, 1.0);
      rawField = pow(rawField, 1.45);

      // Internal billowing wispy cloud structure
      float cloudTex = fbm(warp * 1.90 + vec2(t * 0.22, -t * 0.18));
      float wisp = smoothstep(0.22, 0.92, cloudTex);
      float nebula = rawField * (0.45 + 0.65 * wisp);

      // Soft center readability attenuation so headline and frosted pill remain crisp
      float centerFade = mix(0.20, 1.0, smoothstep(0.18, 0.74, length(p * vec2(0.75, 1.0))));
      nebula = clamp(nebula * centerFade, 0.0, 1.0);

      // High-ISO photographic stippled grain (80% static emulsion + 20% gentle 8fps shimmer)
      vec2 px = gl_FragCoord.xy;
      float tick = floor(u_time * 8.0);
      float gStatic = hash12(px);
      float gLive = hash12(px + vec2(tick * 13.7, tick * 7.3));
      float gFine = mix(gStatic, gLive, 0.20);
      float gMid = hash12(floor(px * 0.55) + vec2(41.0, 19.0));
      float grain = mix(gFine, gMid, 0.25);

      // Base deep midnight navy (#020E20 -> #031B36)
      vec3 baseNavy = mix(
        vec3(0.008, 0.055, 0.125),
        vec3(0.014, 0.106, 0.212),
        clamp(0.38 + 0.52 * cloudTex, 0.0, 1.0)
      );

      // Luminous silver-white nebula with gentle warm dusty-rose undertone on bottom-left lobe
      vec3 coolWhite = vec3(0.91, 0.95, 1.00);
      vec3 warmRose = vec3(0.85, 0.44, 0.46);
      float warmMask = clamp(l2 * 0.85, 0.0, 1.0);
      vec3 nebulaTint = mix(coolWhite, warmRose, warmMask * 0.24);

      // Soft restrained nebula wash
      vec3 col = mix(baseNavy, nebulaTint, clamp(nebula * 0.28, 0.0, 0.48));

      // Night-photo base grain across dark navy
      col += (grain - 0.5) * 0.11 * vec3(0.78, 0.88, 1.00);

      // Luminance-coupled stippled grain eruption tucked into the two corner clouds
      float stipple = smoothstep(0.64 - nebula * 0.36, 0.98, grain);
      float sparkle = smoothstep(0.92 - nebula * 0.18, 0.995, gFine);
      col += nebulaTint * (stipple * nebula * 0.42 + sparkle * (0.05 + nebula * 0.36));

      gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }
  `;

  function compileShader(type, source) {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  const vs = compileShader(gl.VERTEX_SHADER, VERTEX_SRC);
  const fs = compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SRC);
  if (!vs || !fs) return;

  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return;
  }

  const posLoc = gl.getAttribLocation(program, "a_pos");
  const resLoc = gl.getUniformLocation(program, "u_resolution");
  const timeLoc = gl.getUniformLocation(program, "u_time");

  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW
  );

  gl.useProgram(program);
  gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

  document.body.classList.add("has-webgl-nebula");

  const reducedMotion =
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let rafId = null;
  let resizeRaf = null;
  let startTime = performance.now();
  let pausedAt = 0;
  let elapsedOffset = 0;
  let isActive = false;

  function isNebulaStep() {
    return (document.body.dataset.activeStep || "1") === "1";
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }

  function renderFrame(now) {
    const tSec = (now - startTime + elapsedOffset) * 0.001;
    gl.uniform2f(resLoc, canvas.width, canvas.height);
    gl.uniform1f(timeLoc, tSec);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function tick(now) {
    if (!isActive) return;
    renderFrame(now);
    rafId = requestAnimationFrame(tick);
  }

  function syncState() {
    const shouldRun = isNebulaStep() && !document.hidden;
    if (shouldRun) {
      resize();
      if (reducedMotion) {
        renderFrame(performance.now());
        return;
      }
      if (!isActive) {
        isActive = true;
        if (pausedAt) {
          startTime = performance.now();
          pausedAt = 0;
        }
        rafId = requestAnimationFrame(tick);
      }
    } else if (isActive) {
      isActive = false;
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      elapsedOffset += performance.now() - startTime;
      pausedAt = performance.now();
    }
  }

  window.addEventListener("resize", () => {
    if (resizeRaf !== null) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = null;
      resize();
      if (isNebulaStep() && (reducedMotion || !isActive)) {
        renderFrame(performance.now());
      }
    });
  });

  document.addEventListener("visibilitychange", syncState);

  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    isActive = false;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    document.body.classList.remove("has-webgl-nebula");
  });

  const observer = new MutationObserver(syncState);
  observer.observe(document.body, {
    attributes: true,
    attributeFilter: ["data-active-step"],
  });

  window.FFNebula = { sync: syncState };
  syncState();
})();
