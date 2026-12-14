"""Test actor placement on two logical Ray nodes on a single Linux machine."""
from ray.cluster_utils import Cluster
from test_ray_queue import main


if __name__ == "__main__":
    cluster = Cluster()
    try:
        for _ in range(2):
            cluster.add_node(num_cpus=2, object_store_memory=100 * 1024**2, include_dashboard=False)
        cluster.wait_for_nodes()
        raise SystemExit(main(["--address", cluster.address, "--expect-nodes", "2",
                               "--threads", "2", "--engines", "rust,auto"]))
    finally:
        cluster.shutdown()
