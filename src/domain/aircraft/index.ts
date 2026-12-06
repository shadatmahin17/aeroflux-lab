export type {
  AircraftModelType,
  AircraftModelConfig,
  SimulationParams,
  VisualMode,
} from '../../types/aerodynamics';
export {
  AIRCRAFT_MODELS,
  getNominalPresetState,
  resolveAircraftConfig,
} from '../../shared/aircraftCatalog';
export {
  CANONICAL_COORDINATE_SYSTEM,
  buildAircraftGeometryContract,
  type AircraftGeometry,
  type CoordinateSystemSpec,
} from '../../simulation/contracts/ScientificContracts';
