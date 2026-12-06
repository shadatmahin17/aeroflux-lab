import { neutralizeCsvCell, sanitizeDownloadFilename } from '../lib/security.ts';

function triggerClientDownload(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', sanitizeDownloadFilename(fileName, 'aeromatrix_chart.dat'));
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  setTimeout(() => {
    if (link.parentNode) {
      link.parentNode.removeChild(link);
    }
    URL.revokeObjectURL(url);
  }, 2000);
}

/**
 * Exports an SVG element directly as a vector .svg file (pure DOM/client utility).
 */
export function downloadSvgElement(svgElement: SVGSVGElement, baseName: string): string {
  const clone = svgElement.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');

  const existingRect = clone.querySelector('rect.export-bg');
  if (!existingRect) {
    const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bgRect.setAttribute('width', '100%');
    bgRect.setAttribute('height', '100%');
    bgRect.setAttribute('fill', '#070b14');
    clone.insertBefore(bgRect, clone.firstChild);
  }

  const serializer = new XMLSerializer();
  const svgString = serializer.serializeToString(clone);
  const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
  const fileName = `${baseName}.svg`;

  triggerClientDownload(blob, fileName);
  return fileName;
}

/**
 * Renders an SVG element into an in-memory Canvas at high DPI and downloads as PNG.
 */
export function downloadSvgAsPng(
  svgElement: SVGSVGElement,
  baseName: string,
  pixelRatio = 2
): Promise<string> {
  return new Promise((resolve, reject) => {
    try {
      const clone = svgElement.cloneNode(true) as SVGSVGElement;
      clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');

      const existingRect = clone.querySelector('rect.export-bg');
      if (!existingRect) {
        const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        bgRect.setAttribute('width', '100%');
        bgRect.setAttribute('height', '100%');
        bgRect.setAttribute('fill', '#070b14');
        clone.insertBefore(bgRect, clone.firstChild);
      }

      const serializer = new XMLSerializer();
      const svgString = serializer.serializeToString(clone);
      const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(svgBlob);

      const viewBox = svgElement.viewBox.baseVal;
      const width =
        (viewBox && viewBox.width > 0 ? viewBox.width : svgElement.clientWidth || 440) *
        pixelRatio;
      const height =
        (viewBox && viewBox.height > 0 ? viewBox.height : svgElement.clientHeight || 190) *
        pixelRatio;

      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          URL.revokeObjectURL(url);
          reject(new Error('Failed to get 2D canvas context'));
          return;
        }

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, width, height);
        ctx.drawImage(img, 0, 0, width, height);
        URL.revokeObjectURL(url);

        canvas.toBlob((blob) => {
          if (!blob) {
            reject(new Error('Canvas toBlob failed'));
            return;
          }
          const fileName = `${baseName}.png`;
          triggerClientDownload(blob, fileName);
          resolve(fileName);
        }, 'image/png');
      };

      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };

      img.src = url;
    } catch (err) {
      reject(err);
    }
  });
}

/**
 * Exports discrete curve point coordinates to CSV locally in browser.
 */
export function downloadCurveDataCSV(
  points: Array<{ x: number; y: number; label?: string }>,
  xName: string,
  yName: string,
  baseName: string
): string {
  const escapeCurveCell = (cell: string | number) =>
    `"${neutralizeCsvCell(cell).replace(/"/g, '""')}"`;
  const header = [escapeCurveCell(xName), escapeCurveCell(yName), '"Status/Label"'].join(',');
  const rows = points.map((pt) =>
    [
      escapeCurveCell(pt.x.toFixed(4)),
      escapeCurveCell(pt.y.toFixed(4)),
      escapeCurveCell(pt.label || ''),
    ].join(',')
  );
  const csvContent = [header, ...rows].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const fileName = sanitizeDownloadFilename(`${baseName}_data.csv`, 'curve_data.csv');

  triggerClientDownload(blob, fileName);
  return fileName;
}
