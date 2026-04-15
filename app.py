import csv
import heapq
import math
from collections import defaultdict, deque
from io import StringIO

import folium
import streamlit as st
import streamlit.components.v1 as components


def calculate_distance(lat1, lon1, lat2, lon2):
    radius = 6371

    lat1 = float(lat1)
    lon1 = float(lon1)
    lat2 = float(lat2)
    lon2 = float(lon2)

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class Airport:
    def __init__(self, iata, name, city, country, lat, lon):
        self.iata = iata
        self.name = name
        self.city = city
        self.country = country
        self.lat = float(lat)
        self.lon = float(lon)


class DelayPredictor:
    def __init__(self):
        self.busy_hubs = {"JFK", "LHR", "DXB", "PEK", "LAX", "ATL", "ORD", "CDG", "FRA"}

    def predict_delay(self, src, dst, distance):
        delay = 10

        if src in self.busy_hubs:
            delay += 20
        if dst in self.busy_hubs:
            delay += 20
        if distance > 5000:
            delay += 15

        return delay


class FlightGraph:
    def __init__(self):
        self.airports = {}
        self.adj_list = defaultdict(list)
        self.delay_predictor = DelayPredictor()

    def add_airport(self, iata, name, city, country, lat, lon):
        self.airports[iata] = Airport(iata, name, city, country, lat, lon)

    def add_route(self, src, dst):
        if src in self.airports and dst in self.airports:
            source_airport = self.airports[src]
            dest_airport = self.airports[dst]

            distance = calculate_distance(
                source_airport.lat,
                source_airport.lon,
                dest_airport.lat,
                dest_airport.lon,
            )

            self.adj_list[src].append((dst, distance))

    def find_path(self, start_code, end_code, use_delay=False):
        if start_code not in self.airports or end_code not in self.airports:
            return None, float("inf"), 0

        if start_code == end_code:
            return [start_code], 0, 1

        pq = [(0, start_code)]
        min_cost = {code: float("inf") for code in self.airports}
        previous = {code: None for code in self.airports}
        min_cost[start_code] = 0
        visited_nodes = 0

        while pq:
            current_cost, current_node = heapq.heappop(pq)

            if current_cost > min_cost[current_node]:
                continue

            visited_nodes += 1

            if current_node == end_code:
                break

            for neighbor, distance in self.adj_list[current_node]:
                weight = distance

                if use_delay:
                    delay = self.delay_predictor.predict_delay(current_node, neighbor, distance)
                    weight += delay * 10

                new_cost = current_cost + weight

                if new_cost < min_cost[neighbor]:
                    min_cost[neighbor] = new_cost
                    previous[neighbor] = current_node
                    heapq.heappush(pq, (new_cost, neighbor))

        if min_cost[end_code] == float("inf"):
            return None, float("inf"), visited_nodes

        path = []
        current = end_code

        while current is not None:
            path.append(current)
            current = previous[current]

        path.reverse()
        return path, min_cost[end_code], visited_nodes

    def find_min_hops_path(self, start_code, end_code):
        if start_code not in self.airports or end_code not in self.airports:
            return None, -1, 0

        if start_code == end_code:
            return [start_code], 0, 1

        queue = deque([start_code])
        visited = {start_code}
        previous = {start_code: None}
        visited_nodes = 0

        while queue:
            current = queue.popleft()
            visited_nodes += 1

            if current == end_code:
                break

            for neighbor, _ in self.adj_list[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    previous[neighbor] = current
                    queue.append(neighbor)

        if end_code not in previous:
            return None, -1, visited_nodes

        path = []
        current = end_code

        while current is not None:
            path.append(current)
            current = previous[current]

        path.reverse()
        return path, len(path) - 1, visited_nodes


def calculate_path_distance(graph, path):
    if not path or len(path) < 2:
        return 0.0

    total_distance = 0.0
    for i in range(len(path) - 1):
        src = path[i]
        dst = path[i + 1]
        source_airport = graph.airports[src]
        dest_airport = graph.airports[dst]

        total_distance += calculate_distance(
            source_airport.lat,
            source_airport.lon,
            dest_airport.lat,
            dest_airport.lon,
        )

    return total_distance


def route_map(graph, path):
    first_airport = graph.airports[path[0]]
    fmap = folium.Map(location=[first_airport.lat, first_airport.lon], zoom_start=3)
    coordinates = []

    for i, code in enumerate(path):
        airport = graph.airports[code]
        coordinates.append((airport.lat, airport.lon))

        if i == 0:
            color = "green"
        elif i == len(path) - 1:
            color = "red"
        else:
            color = "blue"

        folium.Marker(
            location=[airport.lat, airport.lon],
            popup=f"{airport.name} ({code})",
            icon=folium.Icon(color=color),
        ).add_to(fmap)

    folium.PolyLine(coordinates, color="red", weight=3, opacity=0.8).add_to(fmap)
    return fmap


@st.cache_data(show_spinner=False)
def decode_upload(file_bytes):
    return file_bytes.decode("utf-8", errors="ignore")


@st.cache_data(show_spinner=True)
def build_graph(airports_text, routes_text):
    graph = FlightGraph()
    valid_routes = 0
    skipped_routes = 0

    airport_reader = csv.reader(StringIO(airports_text))
    for row in airport_reader:
        if len(row) > 7:
            iata = row[4]
            if iata != "\\N" and iata.strip():
                graph.add_airport(row[4], row[1], row[2], row[3], row[6], row[7])

    route_reader = csv.reader(StringIO(routes_text))
    for row in route_reader:
        if len(row) > 4:
            src = row[2]
            dst = row[4]
            if src in graph.airports and dst in graph.airports:
                graph.add_route(src, dst)
                valid_routes += 1
            else:
                skipped_routes += 1

    total_edges = sum(len(neighbors) for neighbors in graph.adj_list.values())
    busiest = sorted(
        ((code, len(neighbors)) for code, neighbors in graph.adj_list.items()),
        key=lambda item: item[1],
        reverse=True,
    )[:10]

    stats = {
        "airports": len(graph.airports),
        "valid_routes": valid_routes,
        "skipped_routes": skipped_routes,
        "edges": total_edges,
        "outgoing_airports": len(graph.adj_list),
        "busiest": busiest,
    }
    return graph, stats


def display_result_card(title, path, primary_value, primary_label, visited, graph):
    st.subheader(title)
    if not path:
        st.error("No route found for this method.")
        return

    st.write("**Path:**", " -> ".join(path))
    col1, col2, col3 = st.columns(3)
    col1.metric(primary_label, primary_value)
    col2.metric("Flights", len(path) - 1)
    col3.metric("Visited Nodes", visited)
    st.caption(
        f"Approximate geographic distance of this path: {calculate_path_distance(graph, path):,.2f} km"
    )


st.set_page_config(
    page_title="Flight Route Optimization",
    page_icon="✈️",
    layout="wide",
)

st.title("Flight Route Optimization Using ADSA")
st.write(
    "Upload `airports.dat` and `routes.dat` to build the airline graph, compare routing algorithms, and visualize the selected route."
)

with st.sidebar:
    st.header("Dataset Upload")
    airports_file = st.file_uploader("Upload airports.dat", type=["dat", "csv", "txt"])
    routes_file = st.file_uploader("Upload routes.dat", type=["dat", "csv", "txt"])

    st.markdown("**Algorithms included**")
    st.markdown("- Dijkstra for shortest distance")
    st.markdown("- BFS for minimum hops")
    st.markdown("- Delay-aware heuristic routing")

if not airports_file or not routes_file:
    st.info("Upload both datasets from the sidebar to start using the app.")
    st.stop()

airports_text = decode_upload(airports_file.getvalue())
routes_text = decode_upload(routes_file.getvalue())
graph, stats = build_graph(airports_text, routes_text)

st.success("Dataset loaded and graph created successfully.")

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Airports", f"{stats['airports']:,}")
metric2.metric("Valid Routes", f"{stats['valid_routes']:,}")
metric3.metric("Skipped Routes", f"{stats['skipped_routes']:,}")
metric4.metric("Edges", f"{stats['edges']:,}")

with st.expander("View Top 10 Busiest Airports"):
    busiest_rows = []
    for code, count in stats["busiest"]:
        airport = graph.airports[code]
        busiest_rows.append(
            {
                "IATA": code,
                "Airport": airport.name,
                "City": airport.city,
                "Country": airport.country,
                "Outgoing Routes": count,
            }
        )
    st.dataframe(busiest_rows, use_container_width=True)

airport_codes = sorted(graph.airports.keys())

st.header("Route Finder")
col1, col2, col3 = st.columns([1, 1, 1])
source = col1.selectbox("Source Airport", airport_codes, index=airport_codes.index("JFK") if "JFK" in airport_codes else 0)
destination = col2.selectbox(
    "Destination Airport",
    airport_codes,
    index=airport_codes.index("LHR") if "LHR" in airport_codes else min(1, len(airport_codes) - 1),
)
map_choice = col3.selectbox(
    "Map Route To Display",
    ["Dijkstra Shortest Distance", "BFS Minimum Hops", "Delay-Aware Dijkstra"],
)

if source == destination:
    st.warning("Source and destination are the same. Choose different airports for route comparison.")

run = st.button("Run Route Analysis", type="primary")

if run:
    dijkstra_path, dijkstra_cost, dijkstra_visited = graph.find_path(source, destination, use_delay=False)
    bfs_path, bfs_hops, bfs_visited = graph.find_min_hops_path(source, destination)
    smart_path, smart_cost, smart_visited = graph.find_path(source, destination, use_delay=True)

    left, center, right = st.columns(3)
    with left:
        display_result_card(
            "Shortest Distance Route",
            dijkstra_path,
            f"{dijkstra_cost:,.2f} km" if dijkstra_path else "N/A",
            "Distance",
            dijkstra_visited,
            graph,
        )
    with center:
        display_result_card(
            "Minimum Hop Route",
            bfs_path,
            bfs_hops if bfs_path else "N/A",
            "Hops",
            bfs_visited,
            graph,
        )
    with right:
        display_result_card(
            "Delay-Aware Route",
            smart_path,
            f"{smart_cost:,.2f}" if smart_path else "N/A",
            "Cost",
            smart_visited,
            graph,
        )

    st.header("Algorithm Comparison Summary")
    comparison_rows = []
    if dijkstra_path:
        comparison_rows.append(
            {
                "Algorithm": "Dijkstra",
                "Path": " -> ".join(dijkstra_path),
                "Metric": f"{dijkstra_cost:,.2f} km",
                "Flights": len(dijkstra_path) - 1,
                "Visited Nodes": dijkstra_visited,
            }
        )
    if bfs_path:
        comparison_rows.append(
            {
                "Algorithm": "BFS",
                "Path": " -> ".join(bfs_path),
                "Metric": f"{bfs_hops} hops",
                "Flights": len(bfs_path) - 1,
                "Visited Nodes": bfs_visited,
            }
        )
    if smart_path:
        comparison_rows.append(
            {
                "Algorithm": "Delay-Aware Dijkstra",
                "Path": " -> ".join(smart_path),
                "Metric": f"{smart_cost:,.2f} cost",
                "Flights": len(smart_path) - 1,
                "Visited Nodes": smart_visited,
            }
        )
    st.dataframe(comparison_rows, use_container_width=True)

    route_lookup = {
        "Dijkstra Shortest Distance": dijkstra_path,
        "BFS Minimum Hops": bfs_path,
        "Delay-Aware Dijkstra": smart_path,
    }
    selected_path = route_lookup[map_choice]

    st.header("Route Map")
    if selected_path:
        fmap = route_map(graph, selected_path)
        components.html(fmap._repr_html_(), height=600, scrolling=False)
    else:
        st.error("The selected algorithm did not produce a valid route to display on the map.")

    st.header("Project Notes")
    st.markdown(
        """
        - The airline network is modeled as a **weighted directed graph**.
        - **Dijkstra's Algorithm** finds the minimum-distance route.
        - **BFS** finds the route with the minimum number of flight connections.
        - The delay-aware route uses a **heuristic penalty model**, not trained machine learning.
        """
    )

