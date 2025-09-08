import { Injectable } from '@nestjs/common';
import { DbService } from '../db/db.service';

@Injectable()
export class UploadsRepo {
  constructor(private readonly db: DbService) {}

  async createPending(userId: string, key: string, contentType: string, durationMs?: number) {
    const q = `
      INSERT INTO files (user_id, s3_key, content_type, duration_ms, status)
      VALUES ($1, $2, $3, $4, 'pending')
      RETURNING *`;
    const { rows } = await this.db.query(q, [userId, key, contentType, durationMs ?? null]);
    return rows[0];
  }

  async markUploaded(key: string, sizeBytes?: number) {
    const q = `
      UPDATE files
         SET status = 'uploaded', size_bytes = COALESCE($2, size_bytes)
       WHERE s3_key = $1
       RETURNING *`;
    const { rows } = await this.db.query(q, [key, sizeBytes ?? null]);
    return rows[0];
  }
}
