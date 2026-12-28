import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_DIR / "_shared" / "data"
SITES_CSV = DATA_DIR / "processed" / "scenario_sites.csv"
AREAS_KML = DATA_DIR / "input" / "separated_area.kml"
OUTPUT_HTML = PROJECT_DIR / "cell_site_preparation" / "outputs" / "scenario_sites_by_area_map.html"


def parse_kml(path):
    root = ET.parse(path).getroot()
    areas = []
    for placemark in root.findall(".//{*}Placemark"):
        name_node = placemark.find("{*}name")
        name = name_node.text if name_node is not None and name_node.text else ""
        polygon = placemark.find(".//{*}Polygon")
        if polygon is None:
            continue
        outer = polygon.find(".//{*}outerBoundaryIs/{*}LinearRing/{*}coordinates")
        if outer is None or not outer.text:
            continue
        ring = []
        for coordinate in outer.text.strip().split():
            parts = coordinate.split(",")
            if len(parts) >= 2:
                ring.append([float(parts[0]), float(parts[1])])
        if ring:
            areas.append({"name": name, "ring": ring})
    return areas


def point_in_ring(longitude, latitude, ring):
    inside = False
    for index in range(len(ring)):
        longitude_a, latitude_a = ring[index]
        longitude_b, latitude_b = ring[(index + 1) % len(ring)]
        if ((latitude_a > latitude) != (latitude_b > latitude)):
            intersection = (
                (longitude_b - longitude_a)
                * (latitude - latitude_a)
                / (latitude_b - latitude_a)
                + longitude_a
            )
            if longitude < intersection:
                inside = not inside
    return inside


def find_area(longitude, latitude, areas):
    for area in areas:
        if point_in_ring(longitude, latitude, area["ring"]):
            return area
    return None


def read_sites(path):
    sites = []
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for row in reader:
            technology = (row.get("technology") or "").strip()
            if technology == "ASSUMED_FOR_SIMULATION":
                technology = (row.get("capacity_technology") or "").strip()
            if technology not in {"4G", "5G"}:
                continue
            try:
                latitude = float(row["latitude"])
                longitude = float(row["longitude"])
            except (TypeError, ValueError):
                continue
            sites.append({
                "latitude": latitude,
                "longitude": longitude,
                "technology": technology,
                "operator": (row.get("operator") or "").strip(),
                "id": (row.get("rrh_id") or "").strip(),
                "source_type": (row.get("source_type") or "").strip(),
                "is_synthetic": (row.get("is_synthetic") or "").strip(),
            })
    return sites


def create_map():
    areas = parse_kml(AREAS_KML)
    if len(areas) != 2:
        raise ValueError(f"Se esperaban 2 áreas en {AREAS_KML.name}; se encontraron {len(areas)}.")

    urban = next((area for area in areas if "barcelona" in area["name"].casefold()), areas[1])
    other = next((area for area in areas if area is not urban), None)

    area_features = [
        {
            "type": "Feature",
            "properties": {
                "name": "Área urbana",
                "color": "#ff0000",
                "fillColor": "#ff0000",
            },
            "geometry": {"type": "Polygon", "coordinates": [[
                [longitude, latitude] for longitude, latitude in urban["ring"]
            ]]},
        },
        {
            "type": "Feature",
            "properties": {
                "name": "Otra área",
                "color": "#0066ff",
                "fillColor": "#0066ff",
            },
            "geometry": {"type": "Polygon", "coordinates": [[
                [longitude, latitude] for longitude, latitude in other["ring"]
            ]]},
        },
    ]

    grouped = {
        "urban": {"4G": [], "5G": [], "synthetic": []},
        "other": {"4G": [], "5G": [], "synthetic": []},
    }
    outside = 0
    for site in read_sites(SITES_CSV):
        assigned = find_area(site["longitude"], site["latitude"], [urban, other])
        is_synthetic = site["is_synthetic"].casefold() == "true"
        if assigned is urban:
            grouped["urban"]["synthetic" if is_synthetic else site["technology"]].append(site)
        elif assigned is other:
            grouped["other"]["synthetic" if is_synthetic else site["technology"]].append(site)
        else:
            outside += 1

    center = (
        sum(site["latitude"] for group in grouped.values() for tech in group.values() for site in tech)
        / sum(len(tech) for group in grouped.values() for tech in group.values())
    )
    longitude_values = [
        site["longitude"] for group in grouped.values() for tech in group.values() for site in tech
    ]
    center_longitude = sum(longitude_values) / len(longitude_values)

    counts = {
        area: {technology: len(sites) for technology, sites in technologies.items()}
        for area, technologies in grouped.items()
    }
    area_geojson = json.dumps({"type": "FeatureCollection", "features": area_features}, ensure_ascii=False)
    sites_json = json.dumps(grouped, ensure_ascii=False)

    page = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Scenario sites por área</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
  <style>
    html, body, #map {{ height: 100%; margin: 0; }}
    body {{ font-family: Arial, sans-serif; }}
    .legend {{ background: white; padding: 10px 12px; border-radius: 5px; box-shadow: 0 1px 5px #777; line-height: 1.55; }}
    .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 6px; }}
    .area-swatch {{ width: 16px; height: 10px; border-radius: 2px; }}
  </style>
</head>
<body>
  <div id="map"></div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    const map = L.map("map").setView([{center:.6f}, {center_longitude:.6f}], 10);
    L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors"
    }}).addTo(map);

    const areas = {area_geojson};
    const areaLayer = L.geoJSON(areas, {{
      style(feature) {{
        return {{
          color: feature.properties.color,
          weight: 3,
          fillColor: feature.properties.fillColor,
          fillOpacity: 0.12
        }};
      }},
      onEachFeature(feature, layer) {{
        layer.bindTooltip(feature.properties.name);
      }}
    }}).addTo(map);

    const sites = {sites_json};
    const groupedLayers = {{
      "Área urbana 4G": L.layerGroup(),
      "Área urbana 5G": L.layerGroup(),
      "Área urbana sintéticos": L.layerGroup(),
      "Otra área 4G": L.layerGroup(),
      "Otra área 5G": L.layerGroup(),
      "Otra área sintéticos": L.layerGroup()
    }};

    const addSites = (items, layer, fillColor) => {{
      items.forEach(site => {{
        L.circleMarker([site.latitude, site.longitude], {{
          radius: 5,
          color: "#000000",
          weight: 0.7,
          fillColor,
          fillOpacity: 1
        }}        ).bindPopup(
          `<b>${{site.technology}}</b><br>ID: ${{site.id || "-"}}<br>Operador: ${{site.operator || "-"}}<br>Tipo: ${{site.source_type || "-"}}<br>Synthetic: ${{site.is_synthetic || "-"}}`
        ).addTo(layer);
      }});
    }};

    addSites(sites.urban["4G"], groupedLayers["Área urbana 4G"], "#ffb000");
    addSites(sites.urban["5G"], groupedLayers["Área urbana 5G"], "#ff69b4");
    addSites(sites.urban["synthetic"], groupedLayers["Área urbana sintéticos"], "#ffffff");
    addSites(sites.other["4G"], groupedLayers["Otra área 4G"], "#ffb000");
    addSites(sites.other["5G"], groupedLayers["Otra área 5G"], "#ff69b4");
    addSites(sites.other["synthetic"], groupedLayers["Otra área sintéticos"], "#ffffff");
    Object.values(groupedLayers).forEach(layer => layer.addTo(map));

    L.control.layers(null, groupedLayers, {{ collapsed: false }}).addTo(map);
    map.fitBounds(areaLayer.getBounds());

    const legend = L.control({{ position: "bottomright" }});
    legend.onAdd = function() {{
      const div = L.DomUtil.create("div", "legend");
      div.innerHTML = `
        <b>Áreas</b><br>
        <span class="swatch area-swatch" style="background:#ff0000"></span> Área urbana<br>
        <span class="swatch area-swatch" style="background:#0066ff"></span> Otra área<br>
        <b>Tecnología</b><br>
        <span class="swatch" style="background:#ffb000"></span> 4G<br>
        <span class="swatch" style="background:#ff69b4"></span> 5G<br>
        <span class="swatch" style="background:#ffffff;border:1px solid #555"></span> Sintéticos
        <div style="margin-top:5px;font-size:12px">{counts["urban"]["4G"] + counts["other"]["4G"]} 4G · {counts["urban"]["5G"] + counts["other"]["5G"]} 5G · {counts["urban"]["synthetic"] + counts["other"]["synthetic"]} sintéticos<br>{outside} emplazamientos fuera de las áreas</div>`;
      return div;
    }};
    legend.addTo(map);
  </script>
</body>
</html>
"""
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(page, encoding="utf-8")
    print(f"Mapa generado: {OUTPUT_HTML}")
    print(f"Puntos mostrados: {sum(sum(c.values()) for c in counts.values())}; fuera: {outside}")


if __name__ == "__main__":
    create_map()
