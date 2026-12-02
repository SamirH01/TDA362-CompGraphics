#include "Pathtracer.h"
#include <memory>
#include <iostream>
#include <map>
#include <algorithm>
#include "material.h"
#include "embree.h"
#include "sampling.h"
#include "labhelper.h"

using namespace std;
using namespace glm;
using namespace labhelper;

namespace pathtracer
{
///////////////////////////////////////////////////////////////////////////////
// Global variables
///////////////////////////////////////////////////////////////////////////////
Settings settings;
Environment environment;
Image rendered_image;
PointLight point_light;
std::vector<DiscLight> disc_lights;

///////////////////////////////////////////////////////////////////////////
// Restart rendering of image
///////////////////////////////////////////////////////////////////////////
void restart()
{
	// No need to clear image,
	rendered_image.number_of_samples = 0;
}

int getSampleCount()
{
	return rendered_image.number_of_samples;
}

///////////////////////////////////////////////////////////////////////////
// On window resize, window size is passed in, actual size of pathtraced
// image may be smaller (if we're subsampling for speed)
///////////////////////////////////////////////////////////////////////////
void resize(int w, int h)
{
	rendered_image.width = std::max(w / settings.subsampling, 1);
	rendered_image.height = std::max(h / settings.subsampling, 1);
	rendered_image.data.resize(rendered_image.width * rendered_image.height);
	restart();
}

///////////////////////////////////////////////////////////////////////////
/// Return the radiance from a certain direction wi from the environment
/// map.
///////////////////////////////////////////////////////////////////////////
vec3 Lenvironment(const vec3& wi)
{
	const float theta = acos(std::max(-1.0f, std::min(1.0f, wi.y)));
	float phi = atan(wi.z, wi.x);
	if(phi < 0.0f)
		phi = phi + 2.0f * M_PI;
	vec2 lookup = vec2(phi / (2.0 * M_PI), 1 - theta / M_PI);
	return environment.multiplier * environment.map.sample(lookup.x, lookup.y);
}

// Sample a disc point
vec3 samplePointOnDisc(const DiscLight& light)
{
	vec3 n = normalize(light.direction); 
	vec3 tangent = normalize(perpendicular(n));
	vec3 bitangent = normalize(cross(tangent, n));

	float r = light.radius * sqrt(randf());
	float angle =  2 * M_PI * randf();

	return light.position + r * cos(angle) * tangent + r * sin(angle) * bitangent;
}

///////////////////////////////////////////////////////////////////////////
/// Calculate the radiance going from one point (r.hitPosition()) in one
/// direction (-r.d), through path tracing.
///////////////////////////////////////////////////////////////////////////
vec3 Li(Ray& primary_ray)
{
	vec3 L = vec3(0.0f);
	vec3 path_throughput = vec3(1.0);
	Ray current_ray = primary_ray;
	for(int bounces = 0; bounces < settings.max_bounces; bounces++){
	///////////////////////////////////////////////////////////////////
	// Get the intersection information from the ray
	///////////////////////////////////////////////////////////////////
	Intersection hit = getIntersection(current_ray);
	///////////////////////////////////////////////////////////////////
	// Create a Material tree for evaluating brdfs and calculating
	// sample directions.
	///////////////////////////////////////////////////////////////////

	Diffuse diffuse(hit.material->m_color);
	MicrofacetBRDF microfacet(hit.material->m_shininess);
	DielectricBSDF dielectric(&microfacet, &diffuse, hit.material->m_fresnel);
	MetalBSDF metal(&microfacet, hit.material->m_color, hit.material->m_fresnel);
	BSDFLinearBlend metal_blend(hit.material->m_metalness, &metal, &dielectric);
	//BTDF& mat = diffuse;
	BSDF& mat = metal_blend;
	//BSDF& mat = dielectric;


	///////////////////////////////////////////////////////////////////
	// Calculate Direct Illumination from light.
	///////////////////////////////////////////////////////////////////
	{
		const float distance_to_light = length(point_light.position - hit.position);
		const float falloff_factor = 1.0f / (distance_to_light * distance_to_light);
		vec3 Li = point_light.intensity_multiplier * point_light.color * falloff_factor;
		vec3 wi = normalize(point_light.position - hit.position);

		// Shadow ray: start slightly above the surface (avoids hitting the surface
		// itself due to float error), aim at the light, and only search up to the light.
		Ray shadow_ray(hit.position + EPSILON * hit.geometry_normal, wi, 0.0f, distance_to_light);

		// Only add the light's contribution if nothing blocks the path to it (V = 1).
		if(!occluded(shadow_ray))
		{
			L+= path_throughput * mat.f(wi, hit.wo, hit.shading_normal) * Li * std::max(0.0f, dot(wi, hit.shading_normal));
		}
	
	}

	
	for (const DiscLight& light : disc_lights){

		vec3 light_normal = normalize(light.direction);

		vec3 point = samplePointOnDisc(light);
		vec3 vector_to_light = point - hit.position;
		float distance_to_light = length(vector_to_light);
		vec3 wi = normalize(vector_to_light);

		float angle_surface = dot(wi, hit.shading_normal);
		float angle_light = dot(-wi, light_normal);

		//if surface faces away or we see lights backside
		if (angle_surface <= 0 || angle_light <= 0){
			continue;
		}

		// Shadow ray, same as for the point light
		Ray shadow_ray(hit.position + EPSILON * hit.geometry_normal, wi, 0.0f, distance_to_light);
		if(occluded(shadow_ray))
			continue;

		// Monte Carlo estimate: f * Le * cos_s * cos_l * area / d^2
		float area = M_PI * light.radius * light.radius;
		vec3 Le = light.intensity_multiplier * light.color / area;  //light radiance
		L += path_throughput * mat.f(wi, hit.wo, hit.shading_normal) * Le * angle_surface * angle_light * area / (distance_to_light * distance_to_light);
	}
		

	// Add emitted radiance from intersection
	L += path_throughput * hit.material->m_emission;

	// Sample a random incoming direction 
	WiSample r = mat.sample_wi(hit.wo, hit.shading_normal);

	if(r.pdf < EPSILON){
			return L;
	}

		float cosine_term = abs(dot(r.wi, hit.shading_normal));

		// Monte Carlo weight of this bounce: f * cos / pdf
		path_throughput = path_throughput * (r.f * cosine_term) / r.pdf;

		// Nothing more can reach the camera along this path
		if(path_throughput == vec3(0.0f)){
			// Return the final outgoing radiance for the primary ray
			return L;
		}

	current_ray = Ray(hit.position + EPSILON * hit.geometry_normal, r.wi);

	if(!intersect(current_ray)){
			return L + path_throughput * Lenvironment(current_ray.d);
	}
}

	return L;
}

///////////////////////////////////////////////////////////////////////////
/// Used to homogenize points transformed with projection matrices
///////////////////////////////////////////////////////////////////////////
inline static glm::vec3 homogenize(const glm::vec4& p)
{
	return glm::vec3(p * (1.f / p.w));
}

///////////////////////////////////////////////////////////////////////////
/// Trace one path per pixel and accumulate the result in an image
///////////////////////////////////////////////////////////////////////////
void tracePaths(const glm::mat4& V, const glm::mat4& P)
{
	// Stop here if we have as many samples as we want
	if((int(rendered_image.number_of_samples) >= settings.max_paths_per_pixel)
	   && (settings.max_paths_per_pixel != 0))
	{
		return;
	}
	vec3 camera_pos = vec3(glm::inverse(V) * vec4(0.0f, 0.0f, 0.0f, 1.0f));
	// Trace one path per pixel (the omp parallel stuf magically distributes the
	// pathtracing on all cores of your CPU).
	int num_rays = 0;
	vector<vec4> local_image(rendered_image.width * rendered_image.height, vec4(0.0f));

#pragma omp parallel for
	for(int y = 0; y < rendered_image.height; y++)
	{
		for(int x = 0; x < rendered_image.width; x++)
		{
			vec3 color;
			Ray primaryRay;
			primaryRay.o = camera_pos;
			// Create a ray that starts in the camera position and points toward
			// the current pixel on a virtual screen.
			vec2 screenCoord = vec2((float(x) + randf())/ float(rendered_image.width),
			                        (float(y) + randf())/ float(rendered_image.height));
			// Calculate direction
			vec4 viewCoord = vec4(screenCoord.x * 2.0f - 1.0f, screenCoord.y * 2.0f - 1.0f, 1.0f, 1.0f);
			vec3 p = homogenize(inverse(P * V) * viewCoord);
			primaryRay.d = normalize(p - camera_pos);
			// Intersect ray with scene
			if(intersect(primaryRay))
			{
				// If it hit something, evaluate the radiance from that point
				color = Li(primaryRay);
			}
			else
			{
				// Otherwise evaluate environment
				color = Lenvironment(primaryRay.d);
			}
			// Accumulate the obtained radiance to the pixels color
			float n = float(rendered_image.number_of_samples);
			rendered_image.data[y * rendered_image.width + x] =
			    rendered_image.data[y * rendered_image.width + x] * (n / (n + 1.0f))
			    + (1.0f / (n + 1.0f)) * color;
		}
	}
	rendered_image.number_of_samples += 1;
}
}; // namespace pathtracer
