/*
 * True Cook-Torrance Metallic-Roughness PBR + Procedural Studio IBL GLSL Shaders
 * for Y.A.A.C. v1.1 3D PBR Mod (WebGL1 & WebGL2 compatible).
 */

export const MAX_POINT_LIGHTS = 6;

export const PBR_VERT_SRC = `
precision highp float;

attribute vec3 a_pos;
attribute vec3 a_normal;
attribute vec3 a_color;
attribute vec3 a_mat; // x=metallic, y=roughness, z=emissive

uniform mat4 u_proj;
uniform mat4 u_model;
uniform mat3 u_normalMat;

varying vec3 v_worldPos;
varying vec3 v_localPos;
varying vec3 v_normal;
varying vec3 v_color;
varying vec3 v_mat;

void main() {
  vec4 wp = u_model * vec4(a_pos, 1.0);
  gl_Position = u_proj * wp;
  v_worldPos = wp.xyz;
  v_localPos = a_pos;
  v_normal = normalize(u_normalMat * a_normal);
  v_color = a_color;
  v_mat = a_mat;
}
`;

export const PBR_FRAG_SRC = `
precision highp float;

varying vec3 v_worldPos;
varying vec3 v_localPos;
varying vec3 v_normal;
varying vec3 v_color;
varying vec3 v_mat;

uniform vec3 u_camPos;
uniform int u_shaderMode;
uniform float u_time;
uniform float u_animT;
uniform float u_emissiveBoost;
uniform vec3 u_tintOverride;
uniform float u_tintMix;
uniform float u_alpha;
uniform float u_fade;

uniform vec3 u_ptPos[${MAX_POINT_LIGHTS}];
uniform vec3 u_ptColor[${MAX_POINT_LIGHTS}];

const float PI = 3.14159265359;

// Compact 3D procedural hash & value noise
float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

vec3 hash33(vec3 p) {
  p = vec3(
    dot(p, vec3(127.1, 311.7, 74.7)),
    dot(p, vec3(269.5, 183.3, 246.1)),
    dot(p, vec3(113.5, 271.9, 124.6))
  );
  return fract(sin(p) * 43758.5453123);
}

float vnoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(
      mix(hash31(i + vec3(0.0, 0.0, 0.0)), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
      mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x),
      f.y
    ),
    mix(
      mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
      mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x),
      f.y
    ),
    f.z
  );
}

float fbm(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = p * 2.04 + vec3(17.1, 31.7, 11.3);
    a *= 0.5;
  }
  return v;
}

// Returns vec2(f1Dist, f2Dist) in 3D Voronoi cell space
vec2 voronoi3(vec3 x) {
  vec3 n = floor(x);
  vec3 f = fract(x);
  float d1 = 8.0;
  float d2 = 8.0;
  for (int k = -1; k <= 1; k++) {
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec3 g = vec3(float(i), float(j), float(k));
        vec3 o = hash33(n + g);
        vec3 r = g + o - f;
        float d = dot(r, r);
        if (d < d1) {
          d2 = d1;
          d1 = d;
        } else if (d < d2) {
          d2 = d;
        }
      }
    }
  }
  return vec2(sqrt(d1), sqrt(d2));
}

// Cook-Torrance PBR terms
float distributionGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float NdotH2 = NdotH * NdotH;
  float denom = NdotH2 * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 0.0001);
}

float geometrySchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
  return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Procedural studio softbox + deep space IBL environment
vec3 sampleStudioEnv(vec3 R, float roughness) {
  float blur = roughness * roughness;
  // Upper-left warm key softbox
  float keyBox = smoothstep(0.68 - blur * 0.45, 0.96, dot(R, normalize(vec3(-0.52, 0.64, 0.56))));
  // Upper-right cool cyan studio strip
  float coolStrip = smoothstep(0.58 - blur * 0.45, 0.93, dot(R, normalize(vec3(0.72, 0.42, 0.40))));
  // Lower rim bounce
  float rimBand = smoothstep(0.45 - blur * 0.35, 0.85, dot(R, normalize(vec3(0.25, -0.78, 0.42))));
  // Horizon studio sheen
  float horizon = exp(-abs(R.y) * (5.5 - blur * 3.8));

  vec3 spaceBase = mix(vec3(0.03, 0.04, 0.07), vec3(0.09, 0.11, 0.17), clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
  vec3 env = spaceBase;
  env += vec3(2.8, 2.65, 2.45) * keyBox * mix(1.0, 0.38, roughness);
  env += vec3(0.65, 1.15, 1.85) * coolStrip * mix(1.0, 0.42, roughness);
  env += vec3(0.30, 0.38, 0.62) * rimBand * 0.6;
  env += vec3(0.22, 0.25, 0.32) * horizon * 0.55;
  return env;
}

vec3 sampleIrradiance(vec3 N) {
  float up = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  float ul = max(dot(N, normalize(vec3(-0.52, 0.64, 0.56))), 0.0);
  return mix(vec3(0.06, 0.07, 0.11), vec3(0.22, 0.24, 0.30), up) + vec3(0.32, 0.30, 0.28) * ul;
}

vec3 evalDirectLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness, vec3 F0) {
  vec3 H = normalize(V + L);
  float NDF = distributionGGX(N, H, roughness);
  float G = geometrySmith(N, V, L, roughness);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

  vec3 num = NDF * G * F;
  float denom = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
  vec3 specular = num / denom;

  vec3 kS = F;
  vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
  float NdotL = max(dot(N, L), 0.0);
  return (kD * albedo / PI + specular) * radiance * NdotL;
}

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 N = normalize(v_normal);
  vec3 V = normalize(u_camPos - v_worldPos);

  vec3 albedo = mix(v_color, u_tintOverride, u_tintMix);
  float metallic = clamp(v_mat.x, 0.0, 1.0);
  float roughness = clamp(v_mat.y, 0.04, 1.0);
  float emissive = max(v_mat.z, 0.0) * u_emissiveBoost;
  vec3 emissiveColor = albedo;
  float alpha = u_alpha;

  // Object-space procedural PBR material overrides (zero UV seams)
  if (u_shaderMode == 1) {
    // Blue/white glossy marble swirl
    float n = fbm(v_localPos * 2.8);
    float swirl = sin(v_localPos.x * 5.2 + v_localPos.y * 3.8 + n * 7.5);
    float band = smoothstep(-0.22, 0.42, swirl);
    albedo = mix(vec3(0.05, 0.19, 0.58), vec3(0.90, 0.94, 0.99), band);
    roughness = mix(0.10, 0.18, band);
    metallic = 0.08;
  } else if (u_shaderMode == 2) {
    // Mossy olive-green & brown asteroid
    float n1 = fbm(v_localPos * 3.1 + vec3(2.4));
    float mossMask = smoothstep(0.46, 0.62, n1);
    float detail = fbm(v_localPos * 8.5);
    albedo = mix(vec3(0.32, 0.21, 0.11), vec3(0.24, 0.48, 0.16), mossMask) * (0.82 + 0.36 * detail);
    roughness = mix(0.88, 0.72, mossMask);
  } else if (u_shaderMode == 3) {
    // Red/sage cratered asteroid
    float gr = fbm(v_localPos * 6.0);
    vec2 vor = voronoi3(v_localPos * 3.0);
    float rim = smoothstep(0.22, 0.34, vor.x) * (1.0 - smoothstep(0.34, 0.48, vor.x));
    float sage = smoothstep(0.52, 0.72, gr);
    albedo = mix(vec3(0.56, 0.25, 0.18), vec3(0.44, 0.54, 0.40), sage);
    albedo += vec3(0.14, 0.10, 0.08) * rim;
    roughness = 0.78;
  } else if (u_shaderMode == 4) {
    // Grey rocky granite boulder
    float spec = fbm(v_localPos * 9.5);
    float macro = fbm(v_localPos * 3.2);
    albedo = vec3(0.42, 0.43, 0.45) * (0.72 + 0.55 * macro) + vec3(0.08) * smoothstep(0.62, 0.80, spec);
    roughness = 0.84;
  } else if (u_shaderMode == 5) {
    // Metallic charcoal ore with shiny gold mineral veins
    float v = abs(fbm(v_localPos * 3.6 + vec3(4.2)) - 0.5);
    float vein = 1.0 - smoothstep(0.03, 0.09, v);
    albedo = mix(vec3(0.34, 0.36, 0.40), vec3(0.96, 0.76, 0.24), vein);
    metallic = mix(0.55, 0.98, vein);
    roughness = mix(0.44, 0.14, vein);
    emissive = vein * 0.12;
  } else if (u_shaderMode == 6) {
    // Pink coral/bone spiky cluster
    float grain = fbm(v_localPos * 6.5);
    albedo = mix(vec3(0.66, 0.28, 0.28), vec3(0.96, 0.72, 0.66), smoothstep(0.32, 0.74, grain));
    roughness = 0.44;
  } else if (u_shaderMode == 7) {
    // Obsidian outer crust with 3D Voronoi perforations over inner molten core
    float rLocal = length(v_localPos);
    if (rLocal > 0.84) {
      vec2 vor = voronoi3(v_localPos * 2.55);
      if (vor.x < 0.34) discard;
      float edgeGlow = 1.0 - smoothstep(0.34, 0.44, vor.x);
      float crag = fbm(v_localPos * 7.5);
      albedo = mix(vec3(0.08, 0.05, 0.04), vec3(0.24, 0.11, 0.07), crag);
      emissiveColor = vec3(1.0, 0.42, 0.06);
      emissive = edgeGlow * 1.85;
      roughness = 0.74;
    } else {
      float magma = fbm(v_localPos * 5.0 + vec3(u_time * 0.6));
      emissiveColor = mix(vec3(1.0, 0.25, 0.02), vec3(1.0, 0.90, 0.32), smoothstep(0.32, 0.72, magma));
      albedo = emissiveColor;
      emissive = 2.9;
    }
  } else if (u_shaderMode == 8) {
    // Translucent Fresnel 3D energy shield bubble
    float fresnel = pow(clamp(1.0 - abs(dot(N, V)), 0.0, 1.0), 2.1);
    float ripple = 0.5 + 0.5 * sin(v_localPos.x * 0.55 + v_localPos.y * 0.45 - u_time * 6.5);
    albedo = mix(vec3(0.10, 0.35, 0.95), vec3(0.55, 0.86, 1.0), fresnel);
    emissiveColor = albedo;
    emissive = 0.55 + fresnel * 1.35 + ripple * 0.22;
    alpha = clamp(0.14 + fresnel * 0.78 + ripple * 0.05, 0.0, 0.94);
    roughness = 0.06;
    metallic = 0.05;
  } else if (u_shaderMode == 9) {
    // Layered 3D turbulent explosion plasma (animT: 0 -> 1)
    float n = fbm(v_localPos * 0.34 + vec3(u_animT * 2.6));
    if (u_animT > 0.42 && n < (u_animT - 0.38) * 1.45) {
      discard;
    }
    vec3 hot = vec3(1.0, 0.68, 0.10);
    vec3 mid = vec3(1.0, 0.20, 0.005);
    vec3 cool = vec3(0.55, 0.02, 0.0);
    float heat = clamp(1.0 - u_animT * 0.85 + (n - 0.45) * 0.70, 0.0, 1.0);
    vec3 plasma = mix(cool, mix(mid, hot, smoothstep(0.45, 0.88, heat)), smoothstep(0.12, 0.52, heat));
    float intensity = (1.75 - u_animT * 0.65) * (0.75 + 0.5 * n);
    vec3 mapped = pow(acesToneMap(plasma * intensity), vec3(1.0 / 2.2));
    float a = clamp((1.0 - u_animT * 0.65) * (0.75 + n * 0.35), 0.0, 1.0);
    gl_FragColor = vec4(mapped * u_fade, a);
    return;
  }

  vec3 F0 = mix(vec3(0.04), albedo, metallic);

  // Key light (upper-left-front studio light) + cool lower-right rim light
  vec3 L_key = normalize(vec3(-0.52, 0.64, 0.56));
  vec3 L_rim = normalize(vec3(0.72, -0.35, 0.42));
  vec3 Lo = vec3(0.0);
  Lo += evalDirectLight(N, V, L_key, vec3(2.55, 2.45, 2.30), albedo, metallic, roughness, F0);
  Lo += evalDirectLight(N, V, L_rim, vec3(0.52, 0.75, 1.15), albedo, metallic, roughness, F0);

  // Dynamic point lights from active explosions, thrust, and plasma shots
  for (int i = 0; i < ${MAX_POINT_LIGHTS}; i++) {
    vec3 lcol = u_ptColor[i];
    if (dot(lcol, lcol) > 0.0001) {
      vec3 toL = u_ptPos[i] - v_worldPos;
      float dist = length(toL);
      vec3 L = toL / max(dist, 0.001);
      float att = 1.0 / (1.0 + 0.00045 * dist * dist);
      Lo += evalDirectLight(N, V, L, lcol * att, albedo, metallic, roughness, F0);
    }
  }

  // Studio IBL ambient + specular reflection
  vec3 R = reflect(-V, N);
  vec3 F_env = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
  vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - metallic);
  vec3 diffuseIBL = sampleIrradiance(N) * albedo;
  vec3 specIBL = sampleStudioEnv(R, roughness) * F_env;
  vec3 ambient = kD_env * diffuseIBL + specIBL * 0.92;

  vec3 hdr = ambient + Lo + emissiveColor * emissive;
  vec3 mapped = pow(acesToneMap(hdr), vec3(1.0 / 2.2));
  gl_FragColor = vec4(mapped * u_fade, alpha);
}
`;

export const PARTICLE_VERT_SRC = `
precision highp float;

attribute vec2 a_pos;
attribute vec3 a_color;
attribute float a_size;
attribute float a_glow;

uniform mat4 u_proj;
uniform float u_scale;

varying vec3 v_color;
varying float v_glow;

void main() {
  gl_Position = u_proj * vec4(a_pos, -1.0, 1.0);
  gl_PointSize = a_size * u_scale;
  v_color = a_color;
  v_glow = a_glow;
}
`;

export const PARTICLE_FRAG_SRC = `
precision highp float;

varying vec3 v_color;
varying float v_glow;
uniform float u_fade;

void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r = length(d);
  if (r > 1.0) discard;
  float core = smoothstep(0.55, 0.05, r);
  float halo = exp(-r * r * 3.4) * v_glow;
  float a = clamp(core + halo * 0.55, 0.0, 1.0);
  vec3 col = v_color * (0.9 + core * 0.55 + halo * 0.35) * u_fade;
  gl_FragColor = vec4(col, a);
}
`;
