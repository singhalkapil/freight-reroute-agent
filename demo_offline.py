"""Zero-key offline quickstart demo for Freight Reroute Agent.

Simulates an active NOAA hurricane GeoJSON polygon intersecting the USGAL -> Dallas corridor
with zero external API keys, demonstrating Shapely GIS spatial intersection, detour solving,
HITL >$5,000 governance gate, and ANSI X12 EDI 204 payload generation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from freight_agent.graph.runner import FreightAgentRunner
from freight_agent.models.domain import (
    Coordinates,
    PortLocation,
    ShipmentManifest,
    ShipmentStatus,
)


def main() -> None:
    print("=" * 68)
    print(" FREIGHT REROUTE AGENT — ZERO-KEY OFFLINE QUICKSTART DEMO")
    print("=" * 68)

    manifest = ShipmentManifest(
        shipment_id="SHP-OFFLINE-DEMO",
        origin=PortLocation(
            port_code="USGAL",
            latitude=29.3013,
            longitude=-94.7977,
        ),
        destination=Coordinates(latitude=32.7767, longitude=-96.7970),
        cargo_type="Industrial Machinery",
        demurrage_rate_per_day=8500.0,
        sla_delivery_deadline=datetime.now(UTC) + timedelta(hours=36),
        current_status=ShipmentStatus.IN_TRANSIT,
    )

    mock_geojson_feature = {
        "id": "NOAA-OFFLINE-HURRICANE",
        "type": "Feature",
        "properties": {
            "id": "NOAA-OFFLINE-HURRICANE",
            "event": "Hurricane Warning",
            "severity": "Extreme",
            "headline": "Major Hurricane crossing Texas Gulf Corridor",
            "effective": datetime.now(UTC).isoformat(),
            "expires": (datetime.now(UTC) + timedelta(hours=24)).isoformat(),
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [-96.5, 29.0],
                [-94.0, 29.0],
                [-94.0, 32.0],
                [-96.5, 32.0],
                [-96.5, 29.0],
            ]],
        },
    }

    runner = FreightAgentRunner()
    thread_id = "offline-demo-001"
    with patch(
        "freight_agent.tools.weather.NOAAWeatherClient.fetch_active_alerts",
        return_value=[mock_geojson_feature],
    ):
        for node_name, update in runner.stream_run(manifest, thread_id=thread_id):
            print(f"[NODE] {node_name}")
            for log in update.get("audit_log", []):
                print(f"       -> {log}")
        result = runner.run(manifest, thread_id=thread_id)
        if result.get("requires_human_review"):
            decision = result["decision"]
            print(
                f"\n[HITL GATE TRIGGERED] Surcharge=${decision.selected_route.additional_cost_usd:,.2f} "
                "| Auto-approving in demo..."
            )
            result = runner.resume_human_review(
                thread_id=thread_id, approved=True, comments="Approved in offline demo"
            )

    if result.get("edi_204_payload"):
        print("\nANSI X12 EDI 204 Snippet:")
        print(result["edi_204_payload"][:240] + "...")
    print("\nDemo complete! Zero API keys required.")


if __name__ == "__main__":
    main()
