import collections
from typing import Tuple, List, Callable, Dict, Counter, Union

# --- Type Aliases ---
RouterCoord = Tuple[int, int]
SubCoord = Tuple[int, int, int]
# A Link is a hop between any two addressable points
Link = Tuple[tuple, tuple]
LinkUsage = Counter[Link]
# A Path is a list of router coordinates
Path = List[RouterCoord]
# A RoutingAlgorithm operates on the mesh (routers)
RoutingAlgorithm = Callable[[RouterCoord, RouterCoord, int, int], Path]
# A Path is a list of router coordinates
Path = List[RouterCoord]


# --- Module-level Helper Functions ---
def is_router_coord(coord: tuple) -> bool:
    """Checks if a coordinate is a RouterCoord (x,y)."""
    return isinstance(coord, tuple) and len(coord) == 2

def is_subnode_coord(coord: tuple) -> bool:
    """Checks if a coordinate is a SubCoord (x,y,s)."""
    return isinstance(coord, tuple) and len(coord) == 3


class MeshNoC:
    """
    Simulates a 2D Mesh Network-on-Chip with subnodes.

    This class tracks the usage of directed links, including:
    1. Mesh links (router-to-router)
    2. Injection links (subnode-to-router)
    3. Ejection links (router-to-subnode)
    """

    def __init__(self, width: int, height: int, max_subnodes: int = 16):
        """
        Initializes the mesh network.

        Args:
            width: The width of the mesh (number of routers in X-direction).
            height: The height of the mesh (number of routers in Y-direction).
            max_subnodes: The number of subnodes per router.
        """
        if width <= 0 or height <= 0 or max_subnodes <= 0:
            raise ValueError("Width, height, and max_subnodes must be positive.")
        self.width = width
        self.height = height
        self.max_subnodes = max_subnodes
        self.link_usage: LinkUsage = collections.Counter()
        print(f"Initialized {width}x{height} Mesh NoC with {max_subnodes} subnodes/router.")

    # --- Validation ---

    def _is_valid_router_coord(self, node: RouterCoord) -> bool:
        """Checks if a router coordinate is within the mesh boundaries."""
        x, y = node
        return 0 <= x < self.width and 0 <= y < self.height

    def _is_valid_subnode_coord(self, node: SubCoord) -> bool:
        """Checks if a subnode coordinate is valid."""
        x, y, s_id = node
        router_coord = (x, y)
        return self._is_valid_router_coord(router_coord) and 0 <= s_id < self.max_subnodes

    def _are_routers_adjacent(self, node_from: RouterCoord, node_to: RouterCoord) -> bool:
        """Checks if two router nodes are adjacent."""
        x1, y1 = node_from
        x2, y2 = node_to
        return abs(x1 - x2) + abs(y1 - y2) == 1

    def _get_direction(self, node_from: RouterCoord, node_to: RouterCoord) -> str:
        """Returns the cardinal direction of a mesh link."""
        if not is_router_coord(node_from) or not is_router_coord(node_to):
            return "N/A"

        x1, y1 = node_from
        x2, y2 = node_to

        if x2 > x1: return "E"
        if x2 < x1: return "W"
        if y2 > y1: return "S" # (0,0) is top-left, Y increases downwards
        if y2 < y1: return "N" # Y decreases upwards

        return "Unknown"

    # --- Link Recording ---

    def _validate_and_log_path(self, path: List[tuple]):
        """
        (Private) Validates and logs every hop in a full path.
        This is the core counting mechanism for *all* traffic.
        This method throws Assertions on invalid paths.
        """
        if not path or len(path) < 2:
            print("Warning: Path is too short to contain any links. Skipping.")
            return

        # First, validate all coordinates in the path
        for coord in path:
            if is_router_coord(coord):
                assert self._is_valid_router_coord(coord), \
                    f"AssertionError: Path contains invalid router coordinate: {coord}"
            elif is_subnode_coord(coord):
                assert self._is_valid_subnode_coord(coord), \
                    f"AssertionError: Path contains invalid subnode coordinate: {coord}"
            else:
                raise TypeError(f"Path contains an invalid coordinate format: {coord}")

        # Now, validate and process each hop
        for i in range(len(path) - 1):
            node_from = path[i]
            node_to = path[i+1]

            link: Link = (node_from, node_to)

            # --- Validate the hop logic ---
            from_is_router = is_router_coord(node_from)
            to_is_router = is_router_coord(node_to)

            if not from_is_router and to_is_router:
                # Case 1: Injection (Subnode -> Router)
                # (x,y,s) -> (x,y)
                assert (node_from[0], node_from[1]) == node_to, \
                    f"AssertionError: Invalid Injection hop: {node_from} -> {node_to}. Router coordinates must match."

            elif from_is_router and not to_is_router:
                # Case 2: Ejection (Router -> Subnode)
                # (x,y) -> (x,y,s)
                assert node_from == (node_to[0], node_to[1]), \
                    f"AssertionError: Invalid Ejection hop: {node_from} -> {node_to}. Router coordinates must match."

            elif from_is_router and to_is_router:
                # Case 3: Mesh Hop (Router -> Router)
                # (x1,y1) -> (x2,y2)
                assert self._are_routers_adjacent(node_from, node_to), \
                    f"AssertionError: Invalid Mesh hop: {node_from} -> {node_to}. Routers are not adjacent."

            elif not from_is_router and not to_is_router:
                # Case 4: Subnode -> Subnode (e.g., (1,1,3) -> (1,1,8))
                # This is invalid as it bypasses the router.
                # The path should be (1,1,3) -> (1,1) -> (1,1,8)
                raise AssertionError(f"AssertionError: Invalid Subnode-to-Subnode hop: {node_from} -> {node_to}. Path must route via router.")

            # If all assertions pass, record the link
            self.link_usage[link] += 1

    # --- Public API for Traffic Simulation ---

    def process_arbitrary_path(self, path: List[tuple]):
        """
        Processes a "given" arbitrary path (e.g., from a trace file).
        The path is a list of any valid coordinates (RouterCoord or SubCoord).
        This method validates each hop before logging it.

        Example: [(0,0,1), (0,0), (1,0), (1,1), (1,1,8)]
        """
        print(f"Processing arbitrary path: {path}")
        # This public method is now a wrapper around the core
        # validation/logging logic. The caller is responsible
        # for catching any exceptions.
        self._validate_and_log_path(path)

    def _construct_full_path(self, start_node: SubCoord, target_node: SubCoord, router: RoutingAlgorithm) -> Union[List[tuple], None]:
        """
        (Private) Constructs a full path from a start/target subnode.
        Returns None if no path is needed or if inputs are invalid.
        """
        # 1. Validate inputs
        if not self._is_valid_subnode_coord(start_node):
            print(f"Error: Invalid start_node {start_node}. Packet dropped.")
            return None
        if not self._is_valid_subnode_coord(target_node):
            print(f"Error: Invalid target_node {target_node}. Packet dropped.")
            return None

        start_router: RouterCoord = (start_node[0], start_node[1])
        target_router: RouterCoord = (target_node[0], target_node[1])

        # 2. Check for internal (intra-router) vs. external (inter-router) traffic
        if start_router == target_router:
            # Case A: Internal traffic (same router, different subnode)
            if start_node == target_node:
                print(f"Info: Packet start {start_node} and target {target_node} are the same. No routing needed.")
                return None

            # Construct the full internal path
            return [start_node, start_router, target_node]

        else:
            # Case B: External traffic (different routers)

            # 1. Generate mesh path
            mesh_path = router(start_router, target_router, self.width, self.height)

            # 2. Construct the full path
            # Path is [Inject_Node] + [Router_Path] + [Eject_Node]
            full_path = [start_node] + mesh_path + [target_node]

            # 3. Check if router ended at the right place
            last_router_on_path = mesh_path[-1]
            if last_router_on_path != target_router:
                print(f"Warning: Routing algorithm did not end at target router. Path ended at {last_router_on_path}, target was {target_router}.")
                # The path validation will catch the resulting invalid ejection hop.

            return full_path

    def simulate_packet(self, start_node: SubCoord, target_node: SubCoord, router: RoutingAlgorithm):
        """
        Simulates a single packet from a start subnode to a target subnode
        using a specified routing algorithm for the mesh traversal.

        This method constructs the full path via a helper and feeds it
        into the single validation/logging function.
        """
        # 1. Construct the full path using the helper method
        full_path = self._construct_full_path(start_node, target_node, router)

        # 2. If a valid path was returned, process it
        if full_path:
            # Determine if it was internal or external for logging
            path_type = "internal" if len(full_path) == 3 and is_router_coord(full_path[1]) else "external"
            print(f"Processing {path_type} path: {full_path}")

            try:
                self._validate_and_log_path(full_path)
            except (AssertionError, TypeError, ValueError) as e:
                # This would catch bugs in the routing algorithms or path construction
                print(f"CRITICAL INTERNAL ERROR processing simulated path {full_path}:\n  >>> {e}")

    # --- Reporting ---

    def get_link_usage(self) -> LinkUsage:
        """Returns the dictionary of link usage counts."""
        return self.link_usage

    def get_formatted_link_usage(self) -> str:
        """Returns a user-friendly string of all link usages."""
        if not self.link_usage:
            return "No link usage recorded."

        lines = ["--- Full Link Usage Report ---"]

        # Separate links into types for clarity
        mesh_links = []
        inject_links = []
        eject_links = []
        other_links = []

        for link, count in self.link_usage.items():
            node_from, node_to = link
            if is_router_coord(node_from) and is_router_coord(node_to):
                mesh_links.append((link, count))
            elif is_subnode_coord(node_from) and is_router_coord(node_to):
                inject_links.append((link, count))
            elif is_router_coord(node_from) and is_subnode_coord(node_to):
                eject_links.append((link, count))
            else:
                other_links.append((link, count))

        # Sort by count (descending) then by link representation
        def sort_key(item):
            return (-item[1], str(item[0]))

        if mesh_links:
            lines.append("\n[Mesh Links (Router-to-Router)]")
            for link, count in sorted(mesh_links, key=sort_key):
                # Get cardinal direction for mesh links
                direction = self._get_direction(link[0], link[1])
                lines.append(f"  {link[0]} -> {link[1]} ( {direction} ) : {count} time(s)")

        if inject_links:
            lines.append("\n[Injection Links (Subnode-to-Router)]")
            for link, count in sorted(inject_links, key=sort_key):
                lines.append(f"  {link[0]} -> {link[1]} : {count} time(s)")

        if eject_links:
            lines.append("\n[Ejection Links (Router-to-Subnode)]")
            for link, count in sorted(eject_links, key=sort_key):
                lines.append(f"  {link[0]} -> {link[1]} : {count} time(s)")

        if other_links:
            lines.append("\n[Other Links (e.g., from arbitrary paths)]")
            for link, count in sorted(other_links, key=sort_key):
                lines.append(f"  {link[0]} -> {link[1]} : {count} time(s)")

        return "\n".join(lines)

    def get_visual_link_usage(self) -> str:
        """
        Returns a string visualizing the mesh and the usage of each
        directed link, including Injection/Ejection stats per router.
        """
        if self.width == 0 or self.height == 0:
            return "Cannot visualize empty NoC."

        output_lines = ["\n--- NoC Link Usage Visualizer ---"]

        # 1. Pre-calculate Injection/Ejection counts
        injection_counts = collections.Counter()
        ejection_counts = collections.Counter()

        for (node_from, node_to), count in self.link_usage.items():
            # Check for Injection: Subnode -> Router
            if is_subnode_coord(node_from) and is_router_coord(node_to):
                # Check if subnode belongs to this router
                if (node_from[0], node_from[1]) == node_to:
                    injection_counts[node_to] += count

            # Check for Ejection: Router -> Subnode
            elif is_router_coord(node_from) and is_subnode_coord(node_to):
                # Check if subnode belongs to this router
                if node_from == (node_to[0], node_to[1]):
                    ejection_counts[node_from] += count

        # 2. Calculate padding widths
        max_coord_str = f"({self.width-1},{self.height-1})"
        NODE_WIDTH = max(7, len(max_coord_str))
        # Width for "[I:99 E:99] "
        SUB_STR_WIDTH = 14
        FULL_NODE_WIDTH = NODE_WIDTH + SUB_STR_WIDTH

        # Format: " --[E>00/W<00]-- "
        HLINK_WIDTH = 16

        for y in range(self.height):
            node_line = ""
            vert_line = ""
            for x in range(self.width):
                router_coord = (x, y)

                # 1a. Add Node
                node_str = f"({x},{y})".ljust(NODE_WIDTH)

                # 1b. Add Injection/Ejection stats
                inject_count = injection_counts.get(router_coord, 0)
                eject_count = ejection_counts.get(router_coord, 0)
                sub_str = f"[I:{inject_count: >2} E:{eject_count: >2}]".ljust(SUB_STR_WIDTH)

                node_line += node_str + sub_str

                # 2. Add Horizontal Link (if not last node in row)
                if x < self.width - 1:
                    link_r = (router_coord, (x + 1, y))
                    count_r = self.link_usage.get(link_r, 0) # East-bound
                    link_l = ((x + 1, y), router_coord)
                    count_l = self.link_usage.get(link_l, 0) # West-bound

                    # Use E> (East) and W< (West)
                    h_link_str = f" --[E>{count_r: >2}/W<{count_l: >2}]-- "
                    node_line += h_link_str.ljust(HLINK_WIDTH)

                # 3. Add Vertical Link (if not last row)
                if y < self.height - 1:
                    link_d = (router_coord, (x, y + 1))
                    count_d = self.link_usage.get(link_d, 0) # South-bound
                    link_u = ((x, y + 1), router_coord)
                    count_u = self.link_usage.get(link_u, 0) # North-bound

                    # Use S (South) and N (North)
                    # Format: " [S 0|N 0] " (9 chars)
                    v_link_str = f" [S{count_d: >2}|N{count_u: >2}] "

                    # Pad vertical link string to align under the node string
                    vert_line += v_link_str.ljust(FULL_NODE_WIDTH)

                    # Add padding for the horizontal link space
                    if x < self.width - 1:
                        vert_line += " ".ljust(HLINK_WIDTH)

            output_lines.append(node_line)
            if vert_line:
                output_lines.append(vert_line)

        output_lines.append("-----------------------------------")
        return "\n".join(output_lines)

    def reset_usage(self):
        """Resets all link usage counters to zero."""
        self.link_usage.clear()
        print("\n--- Link usage statistics reset. ---")


# --- Pluggable Routing Algorithms ---

def xy_routing(start_node: RouterCoord, target_node: RouterCoord, width: int, height: int) -> Path:
    """Generates a mesh path using simple X-Y routing."""
    path: Path = [start_node]
    current = start_node

    while current[0] != target_node[0]:
        step = 1 if target_node[0] > current[0] else -1
        current = (current[0] + step, current[1])
        path.append(current)

    while current[1] != target_node[1]:
        step = 1 if target_node[1] > current[1] else -1
        current = (current[0], current[1] + step)
        path.append(current)
    return path

def yx_routing(start_node: RouterCoord, target_node: RouterCoord, width: int, height: int) -> Path:
    """Generates a mesh path using simple Y-X routing."""
    path: Path = [start_node]
    current = start_node

    while current[1] != target_node[1]:
        step = 1 if target_node[1] > current[1] else -1
        current = (current[0], current[1] + step)
        path.append(current)

    while current[0] != target_node[0]:
        step = 1 if target_node[0] > current[0] else -1
        current = (current[0] + step, current[1])
        path.append(current)
    return path


# --- Main execution block to demonstrate usage ---

if __name__ == "__main__":

    # Initialize a 4x4 mesh with 16 subnodes per router
    noc = MeshNoC(width=4, height=4, max_subnodes=16)

    # --- 1. Demonstrate `simulate_packet` with Pluggable Routing ---

    # Define a list of packets by their start and target SUB-NODES
    # (Source_SubCoord, Target_SubCoord)
    packets_to_route = [
        ((0, 0, 1), (3, 2, 5)),  # External
        ((3, 3, 8), (1, 1, 2)),  # External
        ((0, 2, 0), (2, 0, 4)),  # External
        ((1, 1, 3), (1, 1, 8)),  # <<< INTERNAL (same router)
        ((2, 2, 7), (2, 2, 7))   # <<< SAME (no traffic)
    ]

    # --- 1a. Simulate with XY-Routing ---
    print("\n--- Part 1a: Simulating with XY-Routing ---")
    for start, target in packets_to_route:
        noc.simulate_packet(start, target, xy_routing)

    print("\n--- Results for XY-Routing ---")
    print(noc.get_visual_link_usage())
    print(noc.get_formatted_link_usage()) # Show detailed report too

    # --- 1b. Simulate with YX-Routing ---
    noc.reset_usage()
    print("\n--- Part 1b: Simulating with YX-Routing ---")
    for start, target in packets_to_route:
        noc.simulate_packet(start, target, yx_routing)

    print("\n--- Results for YX-Routing ---")
    print(noc.get_visual_link_usage())
    print(noc.get_formatted_link_usage())

    # --- 2. Demonstrate `process_arbitrary_path` ---
    noc.reset_usage()
    print("\n--- Part 2: Processing User-Defined Arbitrary Paths ---")

    # Define a list of packets, each with a pre-defined FULL path
    # This path includes subnode-to-router and router-to-subnode hops
    given_full_paths = [
        # Path for packet 1: (0,0,1) -> (3,1,5)
        [(0, 0, 1), (0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 1, 5)],
        # Path for packet 2: (0,3,2) -> (2,1,0)
        [(0, 3, 2), (0, 3), (0, 2), (0, 1), (1, 1), (2, 1), (2, 1, 0)],
        # Path for packet 3: (0,0,1) -> (2,0,4) with a backtrack
        [(0, 0, 1), (0, 0), (1, 0), (1, 1), (1, 0), (2, 0), (2, 0, 4)]
    ]

    for p in given_full_paths:
        try:
            noc.process_arbitrary_path(p)
        except (AssertionError, TypeError, ValueError) as e:
            print(f"Error processing path {p}: {e}")

    print("\n--- Results for User-Defined Arbitrary Paths (Part 1) ---")
    print(noc.get_visual_link_usage())
    print(noc.get_formatted_link_usage())

    # --- 2b. Demonstrate FAILED arbitrary paths ---
    print("\n--- Part 2b: Demonstrating User-Defined Path Assertions ---")

    invalid_paths = [
        # Invalid mesh hop (not adjacent)
        [(0, 0, 1), (0, 0), (2, 0), (2, 0, 1)],
        # Invalid injection (subnode (0,0,1) to router (1,0))
        [(0, 0, 1), (1, 0), (1, 1), (1, 1, 1)],
        # Invalid ejection (router (1,1) to subnode (2,1,1))
        [(0, 1, 1), (0, 1), (1, 1), (2, 1, 1)],
        # Invalid subnode-to-subnode hop
        [(0, 2, 1), (0, 2, 5)],
        # Invalid router coordinate (out of 4x4 bounds)
        [(0, 0, 1), (0, 0), (0, 4)],
        # Invalid subnode coordinate (out of 16 subnodes)
        [(0, 0, 1), (0, 0), (1, 0), (1, 0, 99)]
    ]

    for p in invalid_paths:
        try:
            noc.process_arbitrary_path(p)
        except (AssertionError, TypeError, ValueError) as e:
            print(f"Successfully caught error for path {p}:\n  >>> {e}\n")
