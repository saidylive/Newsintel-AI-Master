# Event Taxonomy

NewsIntel AI currently supports a small public-safety taxonomy for the extracted events core.

## Event Types

- `road_accident`: Crashes, collisions, and transport accidents involving roads, vehicles, drivers, passengers, or pedestrians.
- `crime`: Crimes and law-enforcement reports, including murder, robbery, theft, arrests, suspects, victims, and police actions.
- `fire_disaster`: Fire, blaze, explosion, burn, and related disaster reports.
- `unknown`: The extractor may use this when a report appears event-like but cannot be confidently classified. `unknown` events are never auto-promoted.

## Promotion Rules

An event can be promoted automatically only when:

- confidence is at least `0.5`;
- event type is not `unknown`;
- either `location_text` or `district` is present;
- schema validation passes.

Road accidents should include at least one available transport-impact metric, such as death count, injury count, or vehicle count.
