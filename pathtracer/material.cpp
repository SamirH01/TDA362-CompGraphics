#include "material.h"
#include "sampling.h"
#include "labhelper.h"

using namespace labhelper;

namespace pathtracer
{
WiSample sampleHemisphereCosine(const vec3& wo, const vec3& n)
{
	mat3 tbn = tangentSpace(n);
	vec3 sample = cosineSampleHemisphere();
	WiSample r;
	r.wi = tbn * sample;
	if(dot(r.wi, n) > 0.0f)
		r.pdf = max(0.0f, dot(r.wi, n)) / M_PI;
	return r;
}

///////////////////////////////////////////////////////////////////////////
// A Lambertian (diffuse) material
///////////////////////////////////////////////////////////////////////////
vec3 Diffuse::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	if(dot(wi, n) <= 0.0f)
		return vec3(0.0f);
	if(!sameHemisphere(wi, wo, n))
		return vec3(0.0f);
	return (1.0f / M_PI) * color;
}

WiSample Diffuse::sample_wi(const vec3& wo, const vec3& n) const
{
	WiSample r = sampleHemisphereCosine(wo, n);
	r.f = f(r.wi, wo, n);
	return r;
}

vec3 MicrofacetBRDF::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	float n_wi = dot(n, wi);
	float n_wo = dot(n, wo);
	// Wrong side of the surface: no reflection. This also guarantees that
	// every division and normalize below is safe.
	if(n_wi <= 0.0f || n_wo <= 0.0f)
		return vec3(0.0f);

	vec3 wh = normalize(wi + wo);
	float n_wh = dot(n, wh);
	float wo_wh = dot(wo, wh);

	// D: fraction of microfacets whose normal is wh.
	float D = (shininess + 2.0f) / (2.0f * M_PI) * pow(n_wh, shininess);
	// G: facets shadowing/masking each other (<= 1).
	float G = min(1.0f, min(2.0f * n_wh * n_wo / wo_wh, 2.0f * n_wh * n_wi / wo_wh));

	return vec3(D * G / (4.0f * n_wo * n_wi));
}

WiSample MicrofacetBRDF::sample_wi(const vec3& wo, const vec3& n) const
{
	WiSample r;
	vec3 tangent = normalize(perpendicular(n));
	vec3 bitangent = normalize(cross(tangent, n));
	float phi = 2.0f * M_PI * randf();
	float cos_theta = pow(randf(), 1.0f / (shininess + 1));
	float sin_theta = sqrt(max(0.0f, 1.0f - cos_theta * cos_theta));
	vec3 wh = normalize(sin_theta * cos(phi) * tangent + 
						sin_theta * sin(phi) * bitangent + 
						cos_theta * n);
	

	// A facet facing away from the viewer can't reflect anything toward wo.
	// Returning pdf = 0 makes Li() end the path (no division by zero below).
	float wo_wh = dot(wo, wh);
	if(wo_wh <= 0.0f)
		return r;
	
	// pdf of wh, then converted to a pdf of wi
	float pdf_wh = (shininess + 1.0f) * pow(dot(n, wh), shininess) / (2.0f * M_PI);
	r.pdf = pdf_wh / (4.0f * wo_wh);
	
	// BRDF value in the chosen direction (0 if wi ended up below the surface)
	r.wi = reflect(-wo, wh);
	r.f = f(r.wi, wo, n);
	return r;
}


float BSDF::fresnel(const vec3& wi, const vec3& wo) const
{
	vec3 wh = normalize(wi + wo);
	
	float angle = dot(wh, wi);
	return R0 + (1.0f - R0) * pow(1.0f - angle, 5.0f);
}


vec3 DielectricBSDF::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	// Light can't arrive from, or leave toward, below this opaque surface.
	if(dot(n, wi) <= 0.0f || dot(n, wo) <= 0.0f)
		return vec3(0.0f);

	float F = fresnel(wi, wo);
	vec3 reflected = reflective_material->f(wi, wo, n);
	vec3 transmitted = transmissive_material->f(wi, wo, n);
	return F * reflected + (1.0f - F) * transmitted;
}

WiSample DielectricBSDF::sample_wi(const vec3& wo, const vec3& n) const
{
	WiSample r;
	if(randf() < 0.5f)
	{
		// Reflection: sample the microfacet BRDF
		r = reflective_material->sample_wi(wo, n);
		r.pdf *= 0.5f;
		float F = fresnel(r.wi, wo);
		r.f *= F;
	}
	else
	{
		// Transmission (diffuse): sample the BTDF
		r = transmissive_material->sample_wi(wo, n);
		r.pdf *= 0.5f;
		float F = fresnel(r.wi, wo);
		r.f *= (1.0f - F);
	}
	return r;
}

vec3 MetalBSDF::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	// Same reasoning as the dielectric: nothing from/towards below the surface,
	// and it keeps normalize(wi + wo) in fresnel() safe.
	if(dot(n, wi) <= 0.0f || dot(n, wo) <= 0.0f)
		return vec3(0.0f);

	float F = fresnel(wi, wo);
	return F * color * reflective_material->f(wi, wo, n);
}

WiSample MetalBSDF::sample_wi(const vec3& wo, const vec3& n) const
{
	WiSample r = reflective_material->sample_wi(wo, n);
	float F = fresnel(r.wi, wo);
	r.f *= F * color;
	return r;
}


vec3 BSDFLinearBlend::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	return w * bsdf0->f(wi, wo, n) + (1.0f - w) * bsdf1->f(wi, wo, n);
}

WiSample BSDFLinearBlend::sample_wi(const vec3& wo, const vec3& n) const
{
	if(randf() < w)
		return bsdf0->sample_wi(wo, n);
	else
		return bsdf1->sample_wi(wo, n);
}


#if SOLUTION_PROJECT == PROJECT_REFRACTIONS
///////////////////////////////////////////////////////////////////////////
// A perfect specular refraction.
///////////////////////////////////////////////////////////////////////////
vec3 GlassBTDF::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	if(sameHemisphere(wi, wo, n))
	{
		return vec3(0);
	}
	else
	{
		return vec3(1);
	}
}

WiSample GlassBTDF::sample_wi(const vec3& wo, const vec3& n) const
{
	WiSample r;

	float eta;
	glm::vec3 N;
	if(dot(wo, n) > 0.0f)
	{
		N = n;
		eta = 1.0f / ior;
	}
	else
	{
		N = -n;
		eta = ior;
	}

	// Alternatively:
	// d = dot(wo, N)
	// k = d * d (1 - eta*eta)
	// wi = normalize(-eta * wo + (d * eta - sqrt(k)) * N)

	// or

	// d = dot(n, wo)
	// k = 1 - eta*eta * (1 - d * d)
	// wi = - eta * wo + ( eta * d - sqrt(k) ) * N

	float w = dot(wo, N) * eta;
	float k = 1.0f + (w - eta) * (w + eta);
	if(k < 0.0f)
	{
		// Total internal reflection
		r.wi = reflect(-wo, n);
	}
	else
	{
		k = sqrt(k);
		r.wi = normalize(-eta * wo + (w - k) * N);
	}
	r.pdf = abs(dot(r.wi, n));
	r.f = vec3(1.0f, 1.0f, 1.0f);

	return r;
}

vec3 BTDFLinearBlend::f(const vec3& wi, const vec3& wo, const vec3& n) const
{
	return w * btdf0->f(wi, wo, n) + (1.0f - w) * btdf1->f(wi, wo, n);
	//     metalness × metal       +  (1 − metalness) × dielectric
}

WiSample BTDFLinearBlend::sample_wi(const vec3& wo, const vec3& n) const
{
	if(randf() < w)
	{
		WiSample r = btdf0->sample_wi(wo, n);
		return r;
	}
	else
	{
		WiSample r = btdf1->sample_wi(wo, n);
		return r;
	}
}

#endif
} // namespace pathtracer
