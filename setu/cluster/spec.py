"""
Cluster specification types for Setu.

Provides DeviceSpec and ClusterSpec — picklable dataclasses that
describe a Setu cluster topology.
"""

import os
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from setu._commons.datatypes import Device
from setu._coordinator import Participant, RegisterSet, Topology


@dataclass
class DeviceSpec:
    """A device with optional register set configuration."""

    device: Device
    register_set: Optional[RegisterSet] = None


@dataclass
class ClusterSpec:
    """Setu cluster specification

    Attributes:
        coordinator_port: Port for the coordinator to bind on.
        nodes: Mapping from node_id to (client_endpoint, device_specs).
            The client_endpoint is a full ZMQ endpoint string, e.g.
            ``"tcp://*:29100"`` or ``"ipc:///tmp/setu_xxx/node.sock"``.
        topology: Optional topology.
        passes: Planner passes to enable.  ``None`` means default behaviour
            (add ShortestPathRouting when topology is set), ``[]`` disables
            all passes (useful for ablation).
    """

    coordinator_port: int
    nodes: Dict[uuid.UUID, Tuple[str, List[DeviceSpec]]]
    topology: Optional[Topology] = None
    passes: Optional[List[str]] = None

    @property
    def coordinator_endpoint(self) -> str:
        return f"tcp://localhost:{self.coordinator_port}"

    def client_endpoint(self, node_id: uuid.UUID) -> str:
        """Return the connect endpoint for the given node's client socket.

        For ``tcp://*:PORT`` bind endpoints, returns ``tcp://localhost:PORT``.
        For ``ipc://`` endpoints, returns the endpoint as-is (bind == connect).
        """
        bind_ep, _ = self.nodes[node_id]
        if bind_ep.startswith("ipc://"):
            return bind_ep
        # tcp://*:PORT  ->  tcp://localhost:PORT
        return bind_ep.replace("tcp://*:", "tcp://localhost:")

    def __post_init__(self) -> None:
        if self.topology is None:
            return

        topo_participants = set()
        for src, dst, _ in self.topology.get_edges():
            topo_participants.add(src)
            topo_participants.add(dst)

        for node_id, (_, device_specs) in self.nodes.items():
            for ds in device_specs:
                p = Participant(node_id, ds.device)
                if p not in topo_participants:
                    raise ValueError(
                        f"Participant {p} from cluster spec is missing "
                        f"from the topology"
                    )

    def with_topology(self, topology: Topology) -> "ClusterSpec":
        """Return a new ClusterSpec with the given topology attached."""
        return ClusterSpec(
            coordinator_port=self.coordinator_port,
            nodes=self.nodes,
            topology=topology,
            passes=self.passes,
        )

    @classmethod
    def make_local_spec(
        cls,
        coordinator_port: int,
        device_specs_per_node: Dict[uuid.UUID, List[DeviceSpec]],
        topology: Optional[Topology] = None,
        passes: Optional[List[str]] = None,
    ) -> "ClusterSpec":
        """Create a ClusterSpec using IPC transport for client sockets.

        Generates ``ipc://`` endpoints under ``/tmp/setu_<session>/``
        so that co-located Client<->NodeAgent communication avoids the
        TCP/IP stack entirely.
        """
        session_id = uuid.uuid4().hex[:12]
        ipc_dir = os.path.join("/tmp", f"setu_{session_id}")
        nodes: Dict[uuid.UUID, Tuple[str, List[DeviceSpec]]] = {}
        for node_id, ds_list in device_specs_per_node.items():
            sock_path = os.path.join(ipc_dir, f"node_{node_id}.sock")
            nodes[node_id] = (f"ipc://{sock_path}", ds_list)
        return cls(
            coordinator_port=coordinator_port,
            nodes=nodes,
            topology=topology,
            passes=passes,
        )
