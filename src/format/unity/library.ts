/**
 * What graphs expect to find in Unity, written again for ShaderHub in HLSL. Only the functions that a graph uses
 * end up in its code, translated like the rest.
 *
 * Unity looks towards +z and the scenes here towards -z, and its sphere is smaller. The graph always works with the
 * space of Unity: scenePosition() and unityPosition() are the only door between both.
 */

/** How much bigger the models are here. */
const SCALE = '2.3';

export const MACROS = [
    'PI 3.14159265', 'TWO_PI 6.28318531', 'FOUR_PI 12.5663706', 'HALF_PI 1.57079633', 'INV_PI 0.318309886', 'INV_TWO_PI 0.159154943',
    'UNITY_PI 3.14159265', 'UNITY_TWO_PI 6.28318531', 'UNITY_HALF_PI 1.57079633', 'FLT_EPSILON 1.192092896e-07', 'FLT_MIN 1.175494351e-38', 'FLT_MAX 3.402823e38', 'HALF_MIN 6.103515625e-5', 'HALF_MAX 65504.0', 'HALF_EPS 4.8828125e-4',
    'SHADERGRAPH_TARGET 1', 'SHADER_TARGET 45', 'UNIVERSAL_PIPELINE_CORE_INCLUDED 1', 'UNIVERSAL_LIGHTING_INCLUDED 1', 'UNITY_VERSION 60000000', 'SHADER_API_WEBGPU 1', '_ADDITIONAL_LIGHTS 1',
    'TEXTURE2D(name) Texture2D name', 'TEXTURE2D_X(name) Texture2D name', 'TEXTURE2D_FLOAT(name) Texture2D name', 'TEXTURECUBE(name) TextureCube name', 'TEXTURE3D(name) Texture3D name', 'TEXTURE2D_ARRAY(name) Texture2DArray name', 'SAMPLER(name) SamplerState name', 'SAMPLER_CMP(name) SamplerState name',
    'TEXTURE2D_PARAM(name, state) Texture2D name, SamplerState state', 'TEXTURE2D_ARGS(name, state) name, state', 'TEXTURECUBE_PARAM(name, state) TextureCube name, SamplerState state', 'TEXTURECUBE_ARGS(name, state) name, state',
    'TEXTURE3D_PARAM(name, state) Texture3D name, SamplerState state', 'TEXTURE3D_ARGS(name, state) name, state', 'TEXTURE2D_ARRAY_PARAM(name, state) Texture2DArray name, SamplerState state', 'TEXTURE2D_ARRAY_ARGS(name, state) name, state',
    'SAMPLE_TEXTURE2D(name, state, uv) name.Sample(state, uv)', 'SAMPLE_TEXTURE2D_X(name, state, uv) name.Sample(state, uv)', 'SAMPLE_TEXTURE2D_LOD(name, state, uv, lod) name.SampleLevel(state, uv, lod)', 'SAMPLE_TEXTURE2D_X_LOD(name, state, uv, lod) name.SampleLevel(state, uv, lod)',
    'SAMPLE_TEXTURE2D_BIAS(name, state, uv, bias) name.SampleBias(state, uv, bias)', 'SAMPLE_TEXTURE2D_GRAD(name, state, uv, x, y) name.SampleGrad(state, uv, x, y)',
    'SAMPLE_TEXTURE2D_ARRAY(name, state, uv, index) name.Sample(state, uv)', 'SAMPLE_TEXTURE2D_ARRAY_LOD(name, state, uv, index, lod) name.SampleLevel(state, uv, lod)',
    'SAMPLE_TEXTURECUBE(name, state, direction) name.Sample(state, direction)', 'SAMPLE_TEXTURECUBE_LOD(name, state, direction, lod) name.SampleLevel(state, direction, lod)',
    'SAMPLE_TEXTURE3D(name, state, uvw) name.Sample(state, uvw)', 'SAMPLE_TEXTURE3D_LOD(name, state, uvw, lod) name.SampleLevel(state, uvw, lod)',
    'LOAD_TEXTURE2D(name, at) name.Load(int3(at, 0))', 'LOAD_TEXTURE2D_LOD(name, at, lod) name.Load(int3(at, lod))',
    'TRANSFORM_TEX(uv, name) ((uv) * name##_ST.xy + name##_ST.zw)',
    'UNITY_BRANCH', 'UNITY_FLATTEN', 'UNITY_LOOP', 'UNITY_UNROLL', 'UNITY_UNROLLX(count)', 'CBUFFER_START(name) cbuffer name {', 'CBUFFER_END }',
    'UNITY_MATRIX_M IdentityMatrix()', 'UNITY_MATRIX_I_M IdentityMatrix()', 'unity_ObjectToWorld IdentityMatrix()', 'unity_WorldToObject IdentityMatrix()',
    'UNITY_MATRIX_V ViewMatrix()', 'UNITY_MATRIX_I_V InverseViewMatrix()', 'UNITY_MATRIX_P ProjectionMatrix()', 'UNITY_MATRIX_I_P InverseProjectionMatrix()',
    'UNITY_MATRIX_VP mul(ProjectionMatrix(), ViewMatrix())', 'UNITY_MATRIX_I_VP mul(InverseViewMatrix(), InverseProjectionMatrix())', 'UNITY_MATRIX_MV ViewMatrix()', 'UNITY_MATRIX_MVP mul(ProjectionMatrix(), ViewMatrix())', 'unity_CameraInvProjection InverseProjectionMatrix()', 'unity_CameraToWorld InverseViewMatrix()',
    '_WorldSpaceCameraPos CameraPosition()', '_Time (iTime * float4(0.05, 1.0, 2.0, 3.0))', '_SinTime sin(iTime * float4(0.125, 0.25, 0.5, 1.0))', '_CosTime cos(iTime * float4(0.125, 0.25, 0.5, 1.0))', '_TimeParameters float4(iTime, sin(iTime), cos(iTime), 0.0)', 'unity_DeltaTime float4(iTimeDelta, 1.0 / iTimeDelta, iTimeDelta, 1.0 / iTimeDelta)',
    '_ScreenParams float4(iResolution, 1.0 + 1.0 / iResolution)', '_ScreenSize float4(iResolution, 1.0 / iResolution)', '_ScaledScreenParams float4(iResolution, 1.0 + 1.0 / iResolution)', '_ScreenPosition',
    '_ProjectionParams float4(1.0, 0.0434783, 43.4783, 0.023)', '_ZBufferParams float4(999.0, 1.0, 22.977, 0.023)', 'unity_OrthoParams float4(0.0, 0.0, 0.0, 0.0)',
    '_MainLightPosition float4(MainLightDirection(), 0.0)', '_MainLightColor float4(1.0, 0.96, 0.88, 1.0)', '_GlossyEnvironmentColor float4(SampleSH(float3(0.0, 1.0, 0.0)), 1.0)', 'unity_StereoEyeIndex 0', 'kDielectricSpec float4(0.04, 0.04, 0.04, 0.96)',
    'UNITY_NEAR_CLIP_VALUE 1.0', 'SHADERPASS 0', 'SHADERPASS_FORWARD 0', 'SHADERPASS_GBUFFER 1', 'SHADERPASS_SHADOWCASTER 2', 'UNITY_RAW_FAR_CLIP_VALUE 0.0', 'UNITY_REVERSED_Z 1', 'MAX_VISIBLE_LIGHTS 16', 'REFLECTION_CAPTURE', 'LIGHT_LOOP_BEGIN(count) for (uint lightIndex = 0u; lightIndex < count; lightIndex++) {', 'LIGHT_LOOP_END }',
    'SHADERGRAPH_MAIN_LIGHT_DIRECTION() MainLightDirection()', 'SHADERGRAPH_OBJECT_POSITION float3(0.0, 0.0, 0.0)', 'SHADERGRAPH_REFLECTION_PROBE(view, normal, lod) GraphSky(reflect(-(view), normal), lod).rgb', 'SHADERGRAPH_BAKED_GI(p, n, s, a, b, c) SampleSH(n)',
    'OUTPUT_LIGHTMAP_UV(a, b, c)', 'OUTPUT_SH(a, b)', 'SAMPLE_GI(a, b, n) SampleSH(n)', 'SAMPLE_SHADOWMASK(uv) float4(1.0, 1.0, 1.0, 1.0)', 'UNITY_SAMPLE_TEX2D(name, uv) name.Sample(uv)', 'UNITY_INITIALIZE_OUTPUT(type, name)', 'ZERO_INITIALIZE(type, name) name = (type)0', 'UNITY_LIGHT_ATTENUATION(a, b, c)',
    'TransformObjectToWorld(p) (p)', 'TransformWorldToObject(p) (p)', 'GetAbsolutePositionWS(p) (p)', 'GetCameraRelativePositionWS(p) (p)', 'GetObjectToWorldMatrix() IdentityMatrix()', 'GetWorldToObjectMatrix() IdentityMatrix()', 'GetWorldToViewMatrix() ViewMatrix()', 'GetViewToWorldMatrix() InverseViewMatrix()', 'GetWorldToHClipMatrix() mul(ProjectionMatrix(), ViewMatrix())', 'GetViewToHClipMatrix() ProjectionMatrix()',
    'GetScaledScreenParams() float4(iResolution, 1.0 + 1.0 / iResolution)', '_RaytracingFrameIndex iFrame', '_MainLightOcclusionProbes float4(0.0, 0.0, 0.0, 0.0)', '_AdditionalLightsCount float4(0.0, 0.0, 0.0, 0.0)', '_AdditionalLightsOcclusionProbes float4(0.0, 0.0, 0.0, 0.0)', '_SubtractiveShadowColor float4(0.4, 0.45, 0.55, 1.0)', 'unity_LODFade float4(1.0, 1.0, 0.0, 0.0)', 'unity_FogColor float4(0.5, 0.55, 0.6, 1.0)', 'unity_FogParams float4(0.0, 0.0, 0.0, 1.0)',
    ...['Ar', 'Ag', 'Ab', 'Br', 'Bg', 'Bb', 'C'].map((name) => `unity_SH${name} float4(0.0, ${name[0] === 'A' ? '0.15, 0.0, 0.29' : '0.0, 0.0, 0.0'})`),
    'GetCameraPositionWS() CameraPosition()', 'GetPrimaryCameraPosition() CameraPosition()', 'IsPerspectiveProjection() true', 'IsGammaSpace() false', 'GetOddNegativeScale() 1.0'
];

const EACH_SIZE = (name: string, parameters: string[], body: string) => ['float', 'float2', 'float3', 'float4'].map((type) => `${type} ${name}(${parameters.map((parameter) => `${type} ${parameter}`).join(', ')}) { ${body.replaceAll('TYPE', type)} }`).join('\n');

export const LIBRARY = `
float iTime;
float iTimeDelta;
int iFrame;
float2 iResolution;
SceneData iScene;

${EACH_SIZE('GraphFmod', ['a', 'b'], 'return a - b * trunc(a / b);')}
${EACH_SIZE('GraphSmoothRange', ['low', 'high', 'x'], 'TYPE t = saturate((x - low) / (high - low)); return t * t * (3.0 - 2.0 * t);')}
float4 GraphTexelSize(UnityTexture2D image) { float2 size = GraphTextureSize(image); return float4(1.0 / size, size); }

// Colors are mixed as light, not as they are stored
float3 SRGBToLinear(float3 color) { return lerp(color / 12.92, pow(max((color + 0.055) / 1.055, 0.0), 2.4), step(0.04045, color)); }
float3 LinearToSRGB(float3 color) { return lerp(color * 12.92, 1.055 * pow(max(color, 0.0), 1.0 / 2.4) - 0.055, step(0.0031308, color)); }
float4 SRGBToLinear(float4 color) { return float4(SRGBToLinear(color.rgb), color.a); }
float4 LinearToSRGB(float4 color) { return float4(LinearToSRGB(color.rgb), color.a); }
float3 FastSRGBToLinear(float3 color) { return SRGBToLinear(color); }
float3 FastLinearToSRGB(float3 color) { return LinearToSRGB(color); }
float Luminance(float3 color) { return dot(color, float3(0.2126729, 0.7151522, 0.0721750)); }
float Luminance(float4 color) { return Luminance(color.rgb); }
float3 RgbToHsv(float3 color) {
    float4 p = lerp(float4(color.bg, -1.0, 2.0 / 3.0), float4(color.gb, 0.0, -1.0 / 3.0), step(color.b, color.g));
    float4 q = lerp(float4(p.xyw, color.r), float4(color.r, p.yzx), step(p.x, color.r));
    float range = q.x - min(q.w, q.y);
    return float3(abs(q.z + (q.w - q.y) / (6.0 * range + 1e-10)), range / (q.x + 1e-10), q.x);
}
float3 HsvToRgb(float3 color) {
    float3 p = abs(frac(color.xxx + float3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return color.z * lerp(float3(1.0, 1.0, 1.0), saturate(p - 1.0), color.y);
}

// Small helpers of Unity
${EACH_SIZE('SafePositivePow', ['base', 'power'], 'return pow(max(abs(base), 1.192093e-07), power);')}
${EACH_SIZE('PositivePow', ['base', 'power'], 'return pow(abs(base), power);')}
${EACH_SIZE('Sq', ['x'], 'return x * x;')}
float Pow4(float x) { return (x * x) * (x * x); }
float Max3(float a, float b, float c) { return max(max(a, b), c); }
float Min3(float a, float b, float c) { return min(min(a, b), c); }
float Remap01(float x, float start, float end) { return saturate((x - start) / (end - start)); }
float CopySign(float x, float s) { return s < 0.0 ? -abs(x) : abs(x); }
float FastSign(float s) { return s < 0.0 ? -1.0 : 1.0; }
float DegToRad(float angle) { return angle * 0.0174532925; }
float RadToDeg(float angle) { return angle * 57.2957795; }
float InverseLerp(float a, float b, float t) { return (t - a) / (b - a); }
bool IsNaN(float x) { return x != x; }
float3 SafeNormalize(float3 v) { return v / sqrt(max(dot(v, v), 1e-20)); }
float3 UnpackNormal(float4 packed) { return packed.xyz * 2.0 - 1.0; }
float3 UnpackNormalRGB(float4 packed) { return packed.xyz * 2.0 - 1.0; }
float3 UnpackNormalRGB(float4 packed, float scale) { return float3((packed.xy * 2.0 - 1.0) * scale, packed.z * 2.0 - 1.0); }
float3 UnpackNormalScale(float4 packed, float scale) { return float3((packed.xy * 2.0 - 1.0) * scale, packed.z * 2.0 - 1.0); }
float3 UnpackNormalmapRGorAG(float4 packed, float scale) { return float3((packed.xy * 2.0 - 1.0) * scale, packed.z * 2.0 - 1.0); }
float3 BlendNormal(float3 a, float3 b) { return normalize(float3(a.xy * b.z + b.xy * a.z, a.z * b.z)); }
float3 BlendNormalRNM(float3 a, float3 b) { float3 t = a + float3(0.0, 0.0, 1.0); float3 u = b * float3(-1.0, -1.0, 1.0); return (t / t.z) * dot(t, u) - u; }

// Spaces
// The world of Unity has its z the other way round and smaller models
float3 UnityPosition(float3 position) { return position * float3(1.0, 1.0, -1.0) / ${SCALE}; }
float3 UnityDirection(float3 direction) { return direction * float3(1.0, 1.0, -1.0); }
float3 ScenePosition(float3 position) { return position * float3(1.0, 1.0, -1.0) * ${SCALE}; }
float3 CameraPosition() { return UnityPosition(iScene.cameraPos); }
float4x4 IdentityMatrix() { return float4x4(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0); }
float4x4 ViewMatrix() {
    float4x4 view = transpose(iScene.view);
    float4 change = float4(1.0, 1.0, -1.0, 1.0 / ${SCALE});
    return float4x4(view[0] * change, view[1] * change, view[2] * change, float4(0.0, 0.0, 0.0, 1.0));
}
float4x4 InverseViewMatrix() {
    float4x4 turn = transpose(ViewMatrix());
    float3 eye = CameraPosition();
    return float4x4(float4(turn[0].xyz, eye.x), float4(turn[1].xyz, eye.y), float4(turn[2].xyz, eye.z), float4(0.0, 0.0, 0.0, 1.0));
}
float4x4 ProjectionMatrix() {
    float4x4 projection = transpose(iScene.projection);
    float4 change = float4(${SCALE}, ${SCALE}, ${SCALE}, 1.0);
    return float4x4(projection[0] * change, projection[1] * change, projection[2] * change, projection[3] * change);
}
float4x4 InverseProjectionMatrix() {
    float4x4 p = ProjectionMatrix();
    return float4x4(1.0 / p[0][0], 0.0, 0.0, 0.0, 0.0, 1.0 / p[1][1], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / p[3][2], 0.0, 0.0, 1.0 / p[2][3], -p[2][2] / (p[2][3] * p[3][2]));
}
float3 TransformWorldToView(float3 position) { return mul(ViewMatrix(), float4(position, 1.0)).xyz; }
float3 TransformViewToWorld(float3 position) { return mul(InverseViewMatrix(), float4(position, 1.0)).xyz; }
float3 TransformWorldToViewDir(float3 direction, bool doNormalize = false) { float3 turned = mul(ViewMatrix(), float4(direction, 0.0)).xyz; return doNormalize ? normalize(turned) : turned; }
float3 TransformWorldToViewNormal(float3 direction, bool doNormalize = false) { return TransformWorldToViewDir(direction, doNormalize); }
float3 TransformViewToWorldDir(float3 direction, bool doNormalize = false) { float3 turned = mul(float4(direction, 0.0), ViewMatrix()).xyz; return doNormalize ? normalize(turned) : turned; }
float3 TransformViewToWorldNormal(float3 direction, bool doNormalize = false) { return TransformViewToWorldDir(direction, doNormalize); }
float3 TransformObjectToWorldDir(float3 direction, bool doNormalize = true) { return doNormalize ? SafeNormalize(direction) : direction; }
float3 TransformWorldToObjectDir(float3 direction, bool doNormalize = true) { return doNormalize ? SafeNormalize(direction) : direction; }
float3 TransformObjectToWorldNormal(float3 normal, bool doNormalize = true) { return doNormalize ? SafeNormalize(normal) : normal; }
float3 TransformWorldToObjectNormal(float3 normal, bool doNormalize = true) { return doNormalize ? SafeNormalize(normal) : normal; }
float3 TransformTangentToWorld(float3 direction, float3x3 basis, bool doNormalize = false) { float3 turned = mul(direction, basis); return doNormalize ? SafeNormalize(turned) : turned; }
float3 TransformTangentToWorldDir(float3 direction, float3x3 basis, bool doNormalize = false) { return TransformTangentToWorld(direction, basis, doNormalize); }
float3 TransformWorldToTangent(float3 direction, float3x3 basis, bool doNormalize = true) { float3 turned = mul(basis, direction); return doNormalize ? SafeNormalize(turned) : turned; }
float3 TransformWorldToTangentDir(float3 direction, float3x3 basis, bool doNormalize = false) { return TransformWorldToTangent(direction, basis, doNormalize); }
float4 TransformWorldToHClip(float3 position) { return mul(float4(ScenePosition(position), 1.0), iScene.viewProjection); }
float4 TransformObjectToHClip(float3 position) { return TransformWorldToHClip(position); }
float4 TransformWViewToHClip(float3 position) { return mul(ProjectionMatrix(), float4(position, 1.0)); }
float3 GetWorldSpaceViewDir(float3 position) { return CameraPosition() - position; }
float3 GetWorldSpaceNormalizeViewDir(float3 position) { return normalize(CameraPosition() - position); }
float3 GetViewForwardDir() { return -ViewMatrix()[2].xyz; }
// Its w is the distance to the camera, in the units of Unity
float4 ComputeScreenPos(float4 position) { return float4((position.xy + position.w) * 0.5, position.zw) / ${SCALE}; }
float4 ComputeScreenPos(float4 position, float projectionSign) { return ComputeScreenPos(position); }
float2 GetNormalizedScreenSpaceUV(float2 pixel) { return pixel / iResolution; }
float2 GetNormalizedScreenSpaceUV(float4 pixel) { return pixel.xy / iResolution; }
float2 ScreenOf(float3 position) { float4 clip = TransformWorldToHClip(position); return clip.xy / clip.w * 0.5 + 0.5; }
float2 ComputeNormalizedDeviceCoordinates(float3 position, float4x4 unused) { return ScreenOf(position); }
// Seen from the camera, its slope goes against the normal of the model on the inside
bool IsFrontFace(float3 position, float3 normal) { return dot(cross(ddy(position), ddx(position)), normal) > 0.0; }

// Depth, from 1 at the camera to 0 far away
float LinearEyeDepth(float depth, float4 params) { return 1.0 / (params.z * depth + params.w); }
float LinearEyeDepth(float3 position, float4x4 view) { return -mul(view, float4(position, 1.0)).z; }
float Linear01Depth(float depth, float4 params) { return 1.0 / (params.x * depth + params.y); }
float DepthOfEye(float eye) { return (1.0 / eye - 0.023) / 22.977; }
float3 ComputeWorldSpacePosition(float2 uv, float depth, float4x4 unused) {
    float eye = LinearEyeDepth(depth, _ZBufferParams);
    float4x4 projection = ProjectionMatrix();
    return TransformViewToWorld(float3((uv * 2.0 - 1.0) * eye * float2(-projection[3][2] / projection[0][0], -projection[3][2] / projection[1][1]), -eye));
}
// The direction that a point of the screen looks at
float3 ScreenRay(float2 uv) {
    float4x4 projection = ProjectionMatrix();
    return TransformViewToWorldDir(float3((uv * 2.0 - 1.0) * float2(-projection[3][2] / projection[0][0], -projection[3][2] / projection[1][1]), -1.0));
}

// Light
struct Light { float3 direction; float3 color; float distanceAttenuation; float shadowAttenuation; uint layerMask; };
struct InputData { float3 positionWS; float4 positionCS; float3 normalWS; float3 viewDirectionWS; float4 shadowCoord; float fogCoord; float3 vertexLighting; float3 bakedGI; float2 normalizedScreenSpaceUV; float4 shadowMask; };
float3 MainLightDirection() { return float3(0.321, 0.766, -0.557); }
Light GetMainLight() {
    Light light;
    light.direction = MainLightDirection();
    light.color = float3(1.0, 0.96, 0.88);
    light.distanceAttenuation = 1.0;
    light.shadowAttenuation = 1.0;
    light.layerMask = 1u;
    return light;
}
Light GetMainLight(float4 shadowCoord) { return GetMainLight(); }
Light GetMainLight(float4 shadowCoord, float3 position, float4 shadowMask) { return GetMainLight(); }
int GetAdditionalLightsCount() { return 0; }
Light GetAdditionalLight(uint index, float3 position) { return GetMainLight(); }
Light GetAdditionalLight(uint index, float3 position, float4 shadowMask) { return GetMainLight(); }
Light GetAdditionalPerObjectLight(int index, float3 position) { return GetMainLight(); }
int GetPerObjectLightIndex(uint index) { return int(index); }
uint GetMeshRenderingLayer() { return 1u; }
uint GetMeshRenderingLightLayer() { return 1u; }
bool IsMatchingLightLayer(uint a, uint b) { return true; }
float4 TransformWorldToShadowCoord(float3 position) { return float4(position, 1.0); }
float MainLightRealtimeShadow(float4 shadowCoord) { return 1.0; }
float MainLightShadow(float4 shadowCoord, float3 position, float4 mask, float4 probes) { return 1.0; }
float AdditionalLightRealtimeShadow(int index, float3 position, float3 direction) { return 1.0; }
float AdditionalLightRealtimeShadow(int index, float3 position) { return 1.0; }
float3 SampleMainLightCookie(float3 position) { return float3(1.0, 1.0, 1.0); }
float3 SampleAdditionalLightCookie(int index, float3 position) { return float3(1.0, 1.0, 1.0); }
void MixRealtimeAndBakedGI(inout Light light, float3 normal, inout float3 bakedGI) { light.distanceAttenuation = 1.0; }
void MixRealtimeAndBakedGI(inout Light light, float3 normal, inout float3 bakedGI, float4 mask) { light.distanceAttenuation = 1.0; }
float3 NormalizeNormalPerPixel(float3 normal) { return normalize(normal); }
float3 LightingLambert(float3 color, float3 direction, float3 normal) { return color * saturate(dot(normal, direction)); }
float3 LightingSpecular(float3 color, float3 direction, float3 normal, float3 view, float4 specular, float smoothness) {
    return color * specular.rgb * pow(saturate(dot(normal, SafeNormalize(direction + view))), smoothness);
}
float3 MixFog(float3 color, float fog) { return color; }
float ComputeFogFactor(float z) { return 0.0; }
float ComputeFogIntensity(float fog) { return 1.0; }
// The light that comes from all around
float3 SampleSH(float3 normal) {
    float3 sides = float3(0.27, 0.29, 0.32);
    return normal.y > 0.0 ? lerp(sides, float3(0.4, 0.46, 0.56), normal.y) : lerp(sides, float3(0.12, 0.11, 0.1), -normal.y);
}
// A sky to reflect, instead of the image of a cubemap. Higher levels are softer
float4 GraphSky(float3 direction, float level) {
    float3 ray = normalize(direction);
    float soft = 0.02 + 0.12 * level;
    float3 above = lerp(float3(0.72, 0.79, 0.86), float3(0.16, 0.3, 0.6), pow(saturate(ray.y), 0.6));
    float3 color = lerp(float3(0.13, 0.12, 0.11), above, smoothstep(-soft, soft, ray.y));
    float sun = pow(saturate(dot(ray, MainLightDirection())), exp2(max(9.0 - level, 1.0)));
    return float4(color + sun * float3(2.4, 2.2, 1.9) / (1.0 + level), 1.0);
}
float3 GlossyEnvironmentReflection(float3 direction, float roughness, float occlusion) { return GraphSky(direction, roughness * 6.0).rgb * occlusion; }
float3 GlossyEnvironmentReflection(float3 direction, float3 position, float roughness, float occlusion, float2 screen) { return GraphSky(direction, roughness * 6.0).rgb * occlusion; }
float3 GlossyEnvironmentReflection(float3 direction, float3 position, float roughness, float occlusion) { return GraphSky(direction, roughness * 6.0).rgb * occlusion; }
// What a point sends to the eye: one light, plus the sky around
float3 ShadeSurface(float3 diffuse, float3 specular, float smoothness, float occlusion, float3 normal, float3 view) {
    float rough = 1.0 - saturate(smoothness);
    float roughness = max(rough * rough, 0.0078);
    Light light = GetMainLight();
    float3 middle = SafeNormalize(light.direction + view);
    float facing = saturate(dot(normal, middle));
    float towards = saturate(dot(light.direction, middle));
    float spread = facing * facing * (roughness * roughness - 1.0) + 1.00001;
    float shine = roughness * roughness / (spread * spread * max(0.1, towards * towards) * (roughness * 4.0 + 2.0));
    float3 direct = (diffuse + specular * shine) * light.color * saturate(dot(normal, light.direction));

    float edge = Pow4(1.0 - saturate(dot(normal, view)));
    float grazing = saturate(1.0 - rough + max(max(specular.r, specular.g), specular.b));
    float3 mirror = GraphSky(reflect(-view, normal), rough * 6.0).rgb * lerp(specular, float3(grazing, grazing, grazing), edge) / (roughness * roughness + 1.0);
    return direct + (diffuse * SampleSH(normal) + mirror) * occlusion;
}
float3 ShadeMetallic(float3 color, float metallic, float smoothness, float occlusion, float3 normal, float3 view) {
    return ShadeSurface(color * 0.96 * (1.0 - metallic), lerp(float3(0.04, 0.04, 0.04), color, metallic), smoothness, occlusion, normal, view);
}
float3 ShadeSpecular(float3 color, float3 specular, float smoothness, float occlusion, float3 normal, float3 view) {
    return ShadeSurface(color * (1.0 - max(max(specular.r, specular.g), specular.b)), specular, smoothness, occlusion, normal, view);
}

// Random numbers. Each version of Unity has its own, so older graphs keep the ones they had
uint HashBits(uint2 cell) {
    uint2 v = cell;
    v.y ^= 1103515245u;
    v.x += v.y;
    v.x *= v.y;
    v.x ^= v.x >> 5u;
    return v.x * 668265261u;
}
float Hash(float2 cell) { return float(HashBits(uint2(int2(round(cell)))) >> 8u) / 16777215.0; }
float2 Hash2(float2 cell) {
    uint2 v = uint2(int2(round(cell)));
    uint x = HashBits(v);
    uint y = (v.y ^ 1103515245u) ^ (x << 3u);
    return float2(uint2(x, y) >> 8u) / 16777215.0;
}
float GenerateHashedRandomFloat(uint x) { return Hash(float2(float(x % 4096u), float(x / 4096u))); }
float GenerateHashedRandomFloat(uint2 v) { return Hash(float2(v)); }
float GenerateHashedRandomFloat(uint3 v) { return Hash(float2(v.xy) + float(v.z) * 17.0); }
float InterleavedGradientNoise(float2 pixel, int frame) { return frac(52.9829189 * frac(dot(pixel + float(frame) * 5.588238, float2(0.06711056, 0.00583715)))); }
float HashSine(float2 cell) { return frac(sin(dot(cell, float2(12.9898, 78.233))) * 43758.5453); }
float2 HashSine2(float2 cell) { return frac(sin(float2(dot(cell, float2(15.27, 99.41)), dot(cell, float2(47.63, 89.98)))) * 46839.32); }
float HashMod(float2 cell) {
    float2 p = fmod(cell, 289.0);
    float x = fmod((34.0 * p.x + 1.0) * p.x, 289.0) + p.y;
    x = fmod((34.0 * x + 1.0) * x, 289.0);
    return frac(x / 41.0) * 2.0 - 1.0;
}

// Noise
float2 GradientDirection(float hash) { return normalize(float2(hash - floor(hash + 0.5), abs(hash) - 0.5)); }
#define GRADIENT_NOISE(NAME, HASH) float NAME(float2 uv, float scale) { \\
    float2 p = uv * scale; \\
    float2 cell = floor(p); \\
    float2 f = frac(p); \\
    float a = dot(GradientDirection(HASH(cell)), f); \\
    float b = dot(GradientDirection(HASH(cell + float2(0.0, 1.0))), f - float2(0.0, 1.0)); \\
    float c = dot(GradientDirection(HASH(cell + float2(1.0, 0.0))), f - float2(1.0, 0.0)); \\
    float d = dot(GradientDirection(HASH(cell + float2(1.0, 1.0))), f - float2(1.0, 1.0)); \\
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); \\
    return lerp(lerp(a, b, f.y), lerp(c, d, f.y), f.x) + 0.5; }
GRADIENT_NOISE(NoiseGradient, Hash)
GRADIENT_NOISE(NoiseGradientMod, HashMod)
#define VALUE_NOISE(NAME, LAYER, HASH) float LAYER(float2 p) { \\
    float2 cell = floor(p); \\
    float2 f = frac(p); \\
    f = f * f * (3.0 - 2.0 * f); \\
    float below = lerp(HASH(cell), HASH(cell + float2(1.0, 0.0)), f.x); \\
    float above = lerp(HASH(cell + float2(0.0, 1.0)), HASH(cell + float2(1.0, 1.0)), f.x); \\
    return lerp(below, above, f.y); } \\
float NAME(float2 uv, float scale) { return LAYER(uv * scale) * 0.125 + LAYER(uv * scale / 2.0) * 0.25 + LAYER(uv * scale / 4.0) * 0.5; }
VALUE_NOISE(NoiseSimple, NoiseLayer, Hash)
VALUE_NOISE(NoiseSimpleSine, NoiseLayerSine, HashSine)
// The distance to the nearest point, and a random number for its cell
#define VORONOI(NAME, HASH) float2 NAME(float2 uv, float angle, float density) { \\
    float2 cell = floor(uv * density); \\
    float2 f = frac(uv * density); \\
    float2 nearest = float2(8.0, 0.0); \\
    for (int y = -1; y <= 1; y++) { \\
        for (int x = -1; x <= 1; x++) { \\
            float2 corner = float2(x, y); \\
            float2 random = HASH(corner + cell); \\
            float2 center = float2(sin(random.y * angle), cos(random.x * angle)) * 0.5 + 0.5; \\
            float d = distance(corner + center, f); \\
            if (d < nearest.x) { nearest = float2(d, center.x); } \\
        } \\
    } \\
    return nearest; }
VORONOI(NoiseVoronoi, Hash2)
VORONOI(NoiseVoronoiSine, HashSine2)
// Instead of a 3D texture
float4 GraphVolume(float3 p) {
    float3 q = p * 8.0;
    float level = floor(q.z);
    float value = lerp(NoiseLayer(q.xy + level * 17.0), NoiseLayer(q.xy + (level + 1.0) * 17.0), frac(q.z));
    return float4(value, value, value, 1.0);
}

// Shapes. Their edges are as wide as a pixel
float EdgeOf(float distance) { return saturate((1.0 - distance) / max(fwidth(distance), 1e-5)); }
float ShapeEllipse(float2 uv, float width, float height) { return EdgeOf(length((uv * 2.0 - 1.0) / float2(width, height))); }
float ShapePolygon(float2 uv, float sides, float width, float height) {
    float shrink = cos(PI / sides);
    float2 p = (uv * 2.0 - 1.0) / float2(width * shrink, height * shrink) * float2(1.0, -1.0);
    float angle = atan2(p.x, p.y);
    float slice = TWO_PI / sides;
    return EdgeOf(cos(floor(0.5 + angle / slice) * slice - angle) * length(p));
}
float ShapeRectangle(float2 uv, float width, float height) {
    float2 d = abs(uv * 2.0 - 1.0) - float2(width, height);
    float2 inside = saturate(1.0 - d / max(fwidth(d), 1e-5));
    return min(inside.x, inside.y);
}
float ShapeRoundedRectangle(float2 uv, float width, float height, float radius) {
    float corner = max(min(min(abs(radius * 2.0), abs(width)), abs(height)), 1e-5);
    return EdgeOf(length(max(abs(uv * 2.0 - 1.0) - float2(width, height) + corner, 0.0)) / corner);
}
float ShapeRoundedPolygon(float2 uv, float width, float height, float sides, float roundness) {
    float2 p = (uv * 2.0 - 1.0) / max(float2(width, height), 1e-6);
    float round = clamp(roundness, 1e-6, 1.0);
    float slice = TWO_PI / floor(abs(sides));
    float halfSlice = slice / 2.0;
    float diagonal = 1.0 / cos(halfSlice);
    float chamfer = round * halfSlice;
    float straight = halfSlice - chamfer;
    float2 center = float2(cos(halfSlice), sin(halfSlice)) * tan(straight) / tan(halfSlice) * diagonal;
    float a = length(center);
    float b = 1.0 - center.x;
    float radius = length(p) * diagonal;
    float angle = fmod(atan2(p.y, p.x) + HALF_PI + TWO_PI + halfSlice, slice);
    angle = abs(angle - halfSlice);
    float turn = 1.0 - (angle - straight) / chamfer;
    float curve = sqrt(max(a * a + b * b - 2.0 * a * b * cos(PI - halfSlice * turn), 1e-6));
    return EdgeOf(halfSlice - angle < chamfer ? radius / curve : cos(angle) * radius);
}
float3 PatternCheckerboard(float2 uv, float3 a, float3 b, float2 frequency) {
    float2 p = (uv + 0.5) * frequency;
    float2 distance = 4.0 * abs(frac(p + 0.25) - 0.5) - 1.0;
    float2 width = max(sqrt(ddx(p) * ddx(p) + ddy(p) * ddy(p)), 1e-6);
    float limit = sqrt(saturate(1.1 - max(width.x, width.y)));
    // With a frequency of 0 there are no squares in that direction, only stripes
    float2 side = width > 1e-6 ? clamp(distance * 0.35 / width, -1.0, 1.0) : float2(-1.0, -1.0);
    return lerp(a, b, saturate(0.5 + 0.5 * side.x * side.y * limit));
}
float PatternDither(float2 screen) {
    float thresholds[16] = { 1.0, 9.0, 3.0, 11.0, 13.0, 5.0, 15.0, 7.0, 4.0, 12.0, 2.0, 10.0, 16.0, 8.0, 14.0, 6.0 };
    uint2 pixel = uint2(screen * iResolution) % 4u;
    return thresholds[pixel.x * 4u + pixel.y] / 17.0;
}

// Coordinates
float2 UvPolar(float2 uv, float2 center, float radialScale, float lengthScale) {
    float2 delta = uv - center;
    return float2(length(delta) * 2.0 * radialScale, atan2(delta.x, delta.y) / 6.28 * lengthScale);
}
float2 UvRotate(float2 uv, float2 center, float angle) {
    float2 delta = uv - center;
    float s = sin(angle);
    float c = cos(angle);
    return float2(delta.x * c + delta.y * s, delta.y * c - delta.x * s) + center;
}
float2 UvTwirl(float2 uv, float2 center, float strength, float2 offset) {
    float2 delta = uv - center;
    float angle = strength * length(delta);
    return float2(cos(angle) * delta.x - sin(angle) * delta.y, sin(angle) * delta.x + cos(angle) * delta.y) + center + offset;
}
float2 UvRadialShear(float2 uv, float2 center, float2 strength, float2 offset) {
    float2 delta = uv - center;
    return uv + float2(delta.y, -delta.x) * dot(delta, delta) * strength + offset;
}
float2 UvSpherize(float2 uv, float2 center, float2 strength, float2 offset) {
    float2 delta = uv - center;
    float squared = dot(delta, delta);
    return uv + delta * squared * squared * strength + offset;
}
float2 UvFlipbook(float2 uv, float width, float height, float tile, float2 invert) {
    float index = floor(fmod(tile + 0.00001, width * height));
    float row = floor((index + 0.5) / width);
    float column = index - width * row;
    return (uv + float2(lerp(column, width - 1.0 - column, invert.x), lerp(row, height - 1.0 - row, invert.y))) / float2(width, height);
}
float2 UvParallax(float height, float amplitude, float3 view) {
    float3 v = normalize(view);
    return (height - 0.5) * amplitude * v.xy / (v.z + 0.42);
}
// Follows the ray under the surface until it meets the height. The last number is that height
float3 UvParallaxOcclusion(UnityTexture2D heights, float4 channel, float2 uv, float3 view, float2 amplitude, float steps, float lod, float threshold) {
    float count = clamp(floor(steps), 1.0, 256.0);
    float2 stride = -view.xy * amplitude / max(view.z, 0.0001) / count;
    float2 offset = float2(0.0, 0.0);
    float ray = 1.0;
    float height = dot(heights.SampleLevel(heights, uv, lod), channel);
    float previous = height;
    for (int i = 0; i < 256; i++) {
        if (float(i) >= count || height > ray) { break; }
        previous = height;
        ray -= 1.0 / count;
        offset += stride;
        height = dot(heights.SampleLevel(heights, uv + offset, lod), channel);
    }
    float after = height - ray;
    float before = ray + 1.0 / count - previous;
    float back = saturate(after / max(after + before, 1e-5));
    return float3(uv + (offset - stride * back) * (1.0 - saturate(lod - threshold)), lerp(height, previous, back));
}

// Normals
float3 NormalFromSlope(float height, float strength, float3 position, float3 normal) {
    float3 dx = ddx(position);
    float3 dy = ddy(position);
    float3 crossX = cross(normal, dx);
    float3 crossY = cross(dy, normal);
    float area = dot(dx, crossY);
    float3 slope = (ddx(height) * crossY + ddy(height) * crossX) * (area < 0.0 ? -1.0 : 1.0) / max(abs(area), 1e-10);
    return SafeNormalize(normal - strength * slope);
}
float3 NormalFromImage(UnityTexture2D heights, float2 uv, float offset, float strength) {
    float step1 = offset * offset * offset * 0.1;
    float here = heights.Sample(heights, uv).r;
    float right = heights.Sample(heights, uv + float2(step1, 0.0)).r;
    float up = heights.Sample(heights, uv + float2(0.0, step1)).r;
    return normalize(cross(float3(1.0, 0.0, (right - here) * strength), float3(0.0, 1.0, (up - here) * strength)));
}
float3 TriplanarWeights(float3 normal, float blend) {
    float3 weights = SafePositivePow(normal, float3(blend, blend, blend));
    return weights / dot(weights, float3(1.0, 1.0, 1.0));
}
float4 TriplanarSample(UnityTexture2D image, float3 position, float3 normal, float tile, float blend) {
    float3 p = position * tile;
    float3 weights = TriplanarWeights(normal, blend);
    return image.Sample(image, p.zy) * weights.x + image.Sample(image, p.xz) * weights.y + image.Sample(image, p.xy) * weights.z;
}
float3 TriplanarNormal(UnityTexture2D image, float3 position, float3 normal, float tile, float blend) {
    float3 p = position * tile;
    float3 weights = TriplanarWeights(normal, blend);
    float3 x = UnpackNormal(image.Sample(image, p.zy));
    float3 y = UnpackNormal(image.Sample(image, p.xz));
    float3 z = UnpackNormal(image.Sample(image, p.xy));
    x = float3(x.xy + normal.zy, abs(x.z) * normal.x);
    y = float3(y.xy + normal.xz, abs(y.z) * normal.y);
    z = float3(z.xy + normal.xy, abs(z.z) * normal.z);
    return x.zyx * weights.x + y.xzy * weights.y + z.xyz * weights.z;
}

// Colors
float3 ColorHue(float3 color, float offset) {
    float3 hsv = RgbToHsv(color);
    float hue = hsv.x + offset;
    return HsvToRgb(float3(hue < 0.0 ? hue + 1.0 : hue > 1.0 ? hue - 1.0 : hue, hsv.yz));
}
float3 ColorWhiteBalance(float3 color, float temperature, float tint) {
    float t1 = temperature * 10.0 / 6.0;
    float x = 0.31271 - t1 * (t1 < 0.0 ? 0.1 : 0.05);
    float y = 2.87 * x - 3.0 * x * x - 0.27509507 + tint * 10.0 / 6.0 * 0.05;
    float3 xyz = float3(x / y, 1.0, (1.0 - x - y) / y);
    float3 white = float3(dot(xyz, float3(0.7328, 0.4296, -0.1624)), dot(xyz, float3(-0.7036, 1.6975, 0.0061)), dot(xyz, float3(0.003, 0.0136, 0.9834)));
    float3 lms = float3(dot(color, float3(0.390405, 0.549941, 0.00892632)), dot(color, float3(0.0708416, 0.963172, 0.00135775)), dot(color, float3(0.0231082, 0.128021, 0.936245)));
    lms *= float3(0.949237, 1.03542, 1.08728) / white;
    return float3(dot(lms, float3(2.85847, -1.62879, -0.024891)), dot(lms, float3(-0.210182, 1.1582, 0.000324281)), dot(lms, float3(-0.041812, -0.118169, 1.06867)));
}
float3 ColorBlackbody(float temperature) {
    float3 color = float3(56100000.0 * pow(temperature, -1.5) + 148.0, 100.04 * log(temperature) - 623.6, 194.18 * log(temperature) - 1448.6);
    return clamp(color, 0.0, 255.0) / 255.0;
}
float3 LinearToOklab(float3 color) {
    float3 lms = pow(max(float3(dot(color, float3(0.41222147, 0.53633254, 0.05144599)), dot(color, float3(0.2119035, 0.68069955, 0.10739696)), dot(color, float3(0.08830246, 0.28171884, 0.6299787))), 0.0), 1.0 / 3.0);
    return float3(dot(lms, float3(0.21045426, 0.7936178, -0.00407205)), dot(lms, float3(1.9779985, -2.4285922, 0.4505937)), dot(lms, float3(0.02590404, 0.78277177, -0.80867577)));
}
float3 OklabToLinear(float3 color) {
    float3 lms = float3(dot(color, float3(1.0, 0.39633778, 0.21580376)), dot(color, float3(1.0, -0.10556135, -0.06385417)), dot(color, float3(1.0, -0.08948418, -1.2914855)));
    lms = lms * lms * lms;
    return float3(dot(lms, float3(4.0767417, -3.3077116, 0.23096993)), dot(lms, float3(-1.268438, 2.6097574, -0.3413194)), dot(lms, float3(-0.00419609, -0.7034186, 1.7076147)));
}
struct Gradient { int mode; int colorsLength; int alphasLength; float4 colors[8]; float2 alphas[8]; };
// Each key has its color and then its place
float4 GradientAt(Gradient gradient, float time) {
    bool smooth1 = gradient.mode == 2;
    float3 color = gradient.colors[0].rgb;
    if (smooth1) { color = LinearToOklab(color); }
    for (int c = 1; c < gradient.colorsLength; c++) {
        float along = saturate((time - gradient.colors[c - 1].w) / max(gradient.colors[c].w - gradient.colors[c - 1].w, 1e-5));
        float3 next = gradient.colors[c].rgb;
        if (smooth1) { next = LinearToOklab(next); }
        color = lerp(color, next, gradient.mode == 1 ? step(0.01, along) : along);
    }
    if (smooth1) { color = OklabToLinear(color); }
    float alpha = gradient.alphas[0].x;
    for (int a = 1; a < gradient.alphasLength; a++) {
        float along = saturate((time - gradient.alphas[a - 1].y) / max(gradient.alphas[a].y - gradient.alphas[a - 1].y, 1e-5));
        alpha = lerp(alpha, gradient.alphas[a].x, gradient.mode == 1 ? step(0.01, along) : along);
    }
    return float4(color, alpha);
}
float RefractIntensity(float cosine, float source, float medium) {
    float ratio = medium / source;
    float base = (ratio - 1.0) / (ratio + 1.0);
    float schlick = 1.0 - lerp(base * base, 1.0, pow(1.0 - saturate(-cosine), 5.0));
    float g2 = ratio * ratio + cosine * cosine - 1.0;
    if (source <= medium) { return saturate(schlick); }
    if (g2 < 0.0) { return 0.0; }
    float g = sqrt(g2);
    float a = (g + cosine) / (g - cosine);
    float b = ((g - cosine) * -cosine - 1.0) / ((g + cosine) * -cosine + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}
`;

/** For graphs that look at what is behind them: a small scene that a Buffer draws, with its distance in the alpha. */
export const SCENE_READERS = `
float3 SampleSceneColor(float2 uv) { return sceneImage.SampleLevel(sceneImage, uv, 0.0).rgb; }
float SceneEyeDepth(float2 uv) { return sceneImage.SampleLevel(sceneImage, uv, 0.0).a; }
float SampleSceneDepth(float2 uv) { return DepthOfEye(SceneEyeDepth(uv)); }
float3 SampleSceneNormals(float2 uv) { return float3(0.0, 1.0, 0.0); }
#define SHADERGRAPH_SAMPLE_SCENE_DEPTH(uv) SampleSceneDepth(uv)
#define SHADERGRAPH_SAMPLE_SCENE_COLOR(uv) SampleSceneColor(uv)
#define SHADERGRAPH_SAMPLE_SCENE_NORMAL(uv) SampleSceneNormals(uv)
`;

export const SCENE = `
// The distance to a sphere, or -1
float HitSphere(float3 origin, float3 ray, float3 center, float radius) {
    float3 to = origin - center;
    float b = dot(to, ray);
    float h = b * b - dot(to, to) + radius * radius;
    return h < 0.0 ? -1.0 : -b - sqrt(h);
}
// Something to look at through the graph. The alpha is the distance to the camera
float4 mainImage(float2 fragUV, float2 fragCoord) {
    float3 origin = CameraPosition();
    float3 forward = ScreenRay(fragUV);
    float3 ray = normalize(forward);
    float nearest = 1000.0;
    float3 normal = float3(0.0, 1.0, 0.0);
    float3 color = float3(0.0, 0.0, 0.0);

    float floorAt = (-0.32 - origin.y) / ray.y;
    if (floorAt > 0.0) {
        nearest = floorAt;
        float3 p = origin + ray * floorAt;
        float2 tile = floor(p.xz * 4.0);
        color = frac((tile.x + tile.y) * 0.5) < 0.25 ? float3(0.55, 0.52, 0.47) : float3(0.3, 0.29, 0.28);
    }
    float4 balls[3] = { float4(0.62, -0.1, 0.35, 0.22), float4(-0.55, -0.16, 0.5, 0.16), float4(-0.1, -0.02, 0.95, 0.3) };
    float3 paints[3] = { float3(0.8, 0.2, 0.1), float3(0.1, 0.35, 0.75), float3(0.85, 0.6, 0.12) };
    for (int i = 0; i < 3; i++) {
        float hit = HitSphere(origin, ray, balls[i].xyz, balls[i].w);
        if (hit > 0.0 && hit < nearest) {
            nearest = hit;
            normal = (origin + ray * hit - balls[i].xyz) / balls[i].w;
            color = paints[i];
        }
    }
    float3 sky = GraphSky(ray, 2.0).rgb * 0.7;
    float3 lit = ShadeMetallic(color, 0.0, 0.4, 1.0, normal, -ray);
    float haze = saturate(nearest / 12.0);
    return float4(lerp(lit, sky, nearest > 999.0 ? 1.0 : haze * haze), nearest / length(forward));
}
`;

/** Puts the model over what is behind it. Here the colors are still light, and this pass turns them into the ones of the screen. */
export const mix = (scene: boolean, blending: number) => `
float4 mainImage(float2 fragUV, float2 fragCoord) {
    // The model. Its alpha is 0 where there is none
    float4 model = modelImage.Sample(modelImage, fragUV);

${
    scene
        ? '    float3 behind = sceneImage.Sample(sceneImage, fragUV).rgb;'
        : `    float2 center = (fragCoord - 0.5 * iResolution) / iResolution.y;
    float3 behind = lerp(float3(0.05, 0.055, 0.08), float3(0.004, 0.004, 0.006), min(length(center) * 1.15, 1.0));`
}
    ${
        [
            'float3 color = lerp(behind, model.rgb, saturate(model.a));',
            '// The graph can add light to what is behind\n    float3 color = behind * (1.0 - saturate(model.a)) + model.rgb * model.a;',
            '// This graph adds its light\n    float3 color = behind + model.rgb * model.a;',
            '// This graph filters what is behind\n    float3 color = lerp(behind, behind * model.rgb, model.a);'
        ][blending] ?? 'float3 color = lerp(behind, model.rgb, saturate(model.a));'
    }
    return float4(LinearToSRGB(color), 1.0);
}
`;
