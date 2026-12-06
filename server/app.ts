import express, { type Express, type NextFunction, type Request, type Response } from 'express';
import { createCfd3dRouter, HttpValidationError } from './routes/cfd3d.ts';

export function createApp(): Express {
  const app = express();

  app.use(express.json({ limit: '4mb' }));

  app.use('/api/cfd/3d', createCfd3dRouter());

  app.use('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    if (res.headersSent) return;

    if (err instanceof HttpValidationError) {
      res.status(err.status).json({ error: err.message });
      return;
    }

    if (err instanceof SyntaxError && 'body' in err) {
      res.status(400).json({ error: 'Malformed JSON request body.' });
      return;
    }

    if (
      typeof err === 'object' &&
      err !== null &&
      'type' in err &&
      (err as { type?: string }).type === 'entity.too.large'
    ) {
      res.status(413).json({ error: 'Request payload exceeds size limit.' });
      return;
    }

    const message = err instanceof Error ? err.message : 'Internal server error.';
    console.error('[server/api] Unhandled error:', err);
    res.status(500).json({ error: message });
  });

  return app;
}
