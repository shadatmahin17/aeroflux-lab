import React, { useId } from 'react';

export interface AeroSpinnerProps {
  size?: 'xs' | 'sm' | 'md' | 'lg';
  tone?: 'dark' | 'light' | 'inherit';
  className?: string;
}

const SIZE_PX: Record<NonNullable<AeroSpinnerProps['size']>, number> = {
  xs: 12,
  sm: 16,
  md: 20,
  lg: 56,
};

export const AeroSpinner: React.FC<AeroSpinnerProps> = ({
  size = 'md',
  tone = 'dark',
  className = '',
}) => {
  const uid = useId().replace(/:/g, '');
  const px = SIZE_PX[size];
  const isDetailed = size === 'md' || size === 'lg';
  const strokeMain = size === 'lg' ? 2.5 : size === 'md' ? 2.8 : 3.2;
  const strokeInner = size === 'lg' ? 1.8 : 2.2;

  const primaryColor =
    tone === 'inherit'
      ? 'currentColor'
      : tone === 'light'
        ? '#1769AA'
        : '#38BDF8';
  const secondaryColor =
    tone === 'inherit'
      ? 'currentColor'
      : tone === 'light'
        ? '#0EA5E9'
        : '#7DD3FC';
  const trackColor =
    tone === 'inherit'
      ? 'rgba(255, 255, 255, 0.22)'
      : tone === 'light'
        ? 'rgba(23, 105, 170, 0.16)'
        : 'rgba(148, 163, 184, 0.20)';

  const gradOuterId = `aero-outer-${uid}`;
  const gradInnerId = `aero-inner-${uid}`;

  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 40 40"
      fill="none"
      aria-hidden="true"
      className={`shrink-0 ${className}`}
    >
      <defs>
        <linearGradient id={gradOuterId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor={primaryColor} stopOpacity="1" />
          <stop offset="55%" stopColor={secondaryColor} stopOpacity="0.55" />
          <stop offset="100%" stopColor={primaryColor} stopOpacity="0" />
        </linearGradient>
        <linearGradient id={gradInnerId} x1="100%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor={secondaryColor} stopOpacity="0.9" />
          <stop offset="100%" stopColor={primaryColor} stopOpacity="0.08" />
        </linearGradient>
      </defs>

      {/* Outer calibrated track */}
      <circle
        cx="20"
        cy="20"
        r="16.5"
        stroke={trackColor}
        strokeWidth={strokeMain}
      />

      {/* Cardinal degree reticle ticks on medium/large instrumentation sizes */}
      {isDetailed && (
        <g stroke={trackColor} strokeWidth={size === 'lg' ? 1.2 : 1.5} strokeLinecap="round">
          <line x1="20" y1="1.5" x2="20" y2="4.2" />
          <line x1="20" y1="35.8" x2="20" y2="38.5" />
          <line x1="1.5" y1="20" x2="4.2" y2="20" />
          <line x1="35.8" y1="20" x2="38.5" y2="20" />
        </g>
      )}

      {/* Primary aerodynamic rotor sweep */}
      <g className="aero-spin-outer" style={{ transformOrigin: '20px 20px' }}>
        <circle
          cx="20"
          cy="20"
          r="16.5"
          stroke={`url(#${gradOuterId})`}
          strokeWidth={strokeMain}
          strokeLinecap="round"
          strokeDasharray="66 40"
        />
        {isDetailed && (
          <circle cx="36.5" cy="20" r={size === 'lg' ? 1.8 : 1.9} fill={primaryColor} />
        )}
      </g>

      {/* Counter-rotating inner vortex ring */}
      {size !== 'xs' && (
        <g className="aero-spin-inner" style={{ transformOrigin: '20px 20px' }}>
          <circle
            cx="20"
            cy="20"
            r="10.5"
            stroke={`url(#${gradInnerId})`}
            strokeWidth={strokeInner}
            strokeLinecap="round"
            strokeDasharray="20 14 14 18"
          />
        </g>
      )}

      {/* Center stagnation / reticle mark for full-viewport loader */}
      {size === 'lg' && (
        <g>
          <path
            d="M14.5 20.5C17 18.2 21.5 18.2 26 20.2C22 21.3 17.5 21.6 14.5 20.5Z"
            fill={primaryColor}
            fillOpacity="0.88"
          />
          <circle cx="20" cy="20" r="4.5" stroke={trackColor} strokeWidth="1" />
        </g>
      )}
    </svg>
  );
};

export interface AeroProcessingHudProps {
  label: string;
  className?: string;
}

export const AeroProcessingHud: React.FC<AeroProcessingHudProps> = ({
  label,
  className = '',
}) => (
  <div
    role="status"
    aria-live="polite"
    className={`aero-hud-enter absolute top-3 left-1/2 -translate-x-1/2 z-20 pointer-events-none overflow-hidden rounded-lg bg-[#151A1E]/95 border border-slate-700/90 shadow-xl ${className}`}
  >
    <div className="flex items-center gap-2.5 px-3.5 py-2 text-[11px] font-mono tabular-nums font-medium text-slate-100 whitespace-nowrap">
      <AeroSpinner size="md" tone="dark" />
      <span className="tracking-wide">{label}</span>
    </div>
    <div className="relative h-[2px] w-full bg-slate-800 overflow-hidden">
      <div className="aero-flow-sweep absolute inset-y-0 left-0 w-2/5 bg-gradient-to-r from-transparent via-[#38BDF8] to-transparent" />
    </div>
  </div>
);
