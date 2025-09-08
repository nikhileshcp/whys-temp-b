import { Injectable } from '@nestjs/common';
import { pg } from '../db/pg';

@Injectable()
export class TranscriptsService {
  // List transcripts for a user
  async listByUser(userId: string, limit = 20, offset = 0) {
    const sql = `
      select t.id,
             t.created_at,
             left(t.text, 200) as snippet,
             t.language,
             t.word_count
      from transcripts t
      join sessions s on s.id = t.session_id
      where s.user_id = $1
      order by t.created_at desc
      limit $2 offset $3
    `;
    const { rows } = await pg.query(sql, [userId, limit, offset]);
    return rows;
  }

  // Get one transcript in full
  async getByIdForUser(id: string, userId: string) {
    const sql = `
      select t.id,
             t.created_at,
             t.text,
             t.language,
             t.word_count
      from transcripts t
      join sessions s on s.id = t.session_id
      where t.id = $1 and s.user_id = $2
      limit 1
    `;
    const { rows } = await pg.query(sql, [id, userId]);
    return rows[0] ?? null;
  }
}