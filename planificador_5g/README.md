# Planificador 5G

Herramienta para decidir cuántos pools de BBU desplegar en el área metropolitana de Barcelona, dónde ponerlos
y qué RRH conectar a cada uno. Se eligen los parámetros en una interfaz, el cálculo corre en segundo plano y
todos los resultados se muestran siempre con los mismos gráficos.

## Uso

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Se abre en http://localhost:8501. No necesita descargar datos; solo el fondo de los mapas usa Internet.

| Paso | Qué se decide | Qué se ve |
|---|---|---|
| 1 · Scenario | RRH reales y sintéticas, separación, semilla | Mapa, RRH por zona y tecnología, distancia entre vecinas |
| 2 · Traffic | Clasificación con datos reales o reparto manual | Mapa por tipo, demanda del día, peso de cada tipo |
| 3 · Planning | Valores de K, métodos, distancia máxima por zona | Progreso de las ejecuciones |
| 4 · Result | K y método que se quieren mirar | Mapa de pools, carga por pool, distancias, desequilibrio durante el día, ganancia de multiplexado |
| 5 · Comparison | Ejecuciones que se comparan | Indicadores según K, distancia frente a desequilibrio, tabla |

Cada ejecución se guarda en `runs/<fecha>_<nombre>/` con su configuración y sus tablas CSV. Se puede borrar la
carpeta sin afectar al resto. Para repetir una sin la interfaz:

```powershell
python -m planner.runs runs/<carpeta>
```

## Métodos

- **Nearest** (más cercano): minimiza la distancia total; cada RRH va al pool más próximo.
- **RRH balance** (balance por RRH): coloca y asigna para que los pools tengan un número parecido de RRH.
- **Traffic balance** (balance por tráfico): mismas ubicaciones, pero iguala el tráfico en la hora punta.
- **Traffic + relocation** (tráfico + reubicación): parte del anterior y mueve pools a otras RRH de su zona mientras mejore el equilibrio.
- **Multiplexing gain** (ganancia de multiplexado): mismas ubicaciones que «RRH balance», pero agrupa RRH cuyos picos no coinciden (Monteiro, 2016). No busca equilibrar los pools.
- **Multiplexing + relocation** (multiplexado + reubicación): parte del anterior y mueve pools a otras RRH de su zona mientras suba la ganancia. Es el más lento.

Los pools se reparten entre las dos zonas (Barcelona y resto del área) en proporción a sus RRH. La distancia
máxima es la de la zona de la RRH. Si un K no puede cubrir todas las RRH, se avisa y se continúa con los demás.

El **CV de tráfico** (*Traffic CV*) es la desviación típica de la carga de los pools dividida entre su media: 0 % es un
reparto perfecto.

La **ganancia de multiplexado** (*Multiplexing gain*) es la suma de los picos de todas las RRH dividida entre la suma de
los picos de los pools: 1 es ninguna ganancia. La **capacidad ahorrada** es 1 − 1/ganancia. Se calcula con todos los métodos.

## Estructura

```
app.py                 interfaz
planner/scenario.py    RRH, zonas, tipo de tráfico y demanda
planner/placement.py   colocación de pools y asignación de RRH
planner/metrics.py     indicadores
planner/charts.py      los gráficos comunes
planner/runs.py        ejecuciones en segundo plano
data/                  datos de entrada
tests/                 python -m unittest
```

## Datos

| Archivo | Contenido |
|---|---|
| `cellular_sites.csv` | Estaciones de Infoantenas (3.507 filas) |
| `study_area.kml`, `zones.kml` | Área de estudio y sus dos zonas; la «Zona 2» del KML es Barcelona |
| `traffic_profiles.csv` | Perfil de tráfico por tipo cada 10 minutos; se usa la media de lunes a viernes |
| `offices.csv` | Oficinas de OpenStreetMap |
| `residential_density.geojson` | Densidad residencial, servicio público del AMB |

## Diferencias con el estudio original

Con los valores por defecto, el escenario es idéntico y los métodos «Nearest» y «RRH balance» dan los
mismos resultados. En los dos métodos de tráfico, los empates se resolvían antes según el error de redondeo;
ahora la carga se cuenta en kB enteros y el resultado es reproducible. Por eso cambian un poco: con K = 35, el
CV de «Traffic balance» se mantiene en 33,47 % y el de «Traffic + relocation» es 17,05 % (antes 16,23 %).

«Multiplexing gain» reproduce los resultados de la rama `feature/multiplexing-gain-balancing` sin límite de capacidad:
la ganancia es idéntica en K = 25, 30, 40 y 45, y en K = 35 es 1,062676 (allí 1,062674), también por el redondeo. En
«Multiplexing + relocation» los empates llevan la búsqueda a otras ubicaciones: con K = 35 da 1,081 (allí 1,079). La
capacidad máxima por pool que admite esa rama no está incluida.
