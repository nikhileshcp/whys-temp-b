import { Injectable, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { Pool } from 'pg';

@Injectable()
export class DbService implements OnModuleInit, OnModuleDestroy {
  private pool!: Pool;

  async onModuleInit() {
    this.pool = new Pool({
      connectionString: process.env.DATABASE_URL, // sslmode=require in URL
      // If your URL lacks sslmode=require, uncomment:
     // ssl: { rejectUnauthorized: false },
      max: 10,        // pool size
      idleTimeoutMillis: 30000,
    });
    // quick connectivity check
    await this.pool.query('select 1');
  }

  async onModuleDestroy() {
    await this.pool?.end().catch(() => {});
  }

  /** Run a query with optional params */
  query<T = any>(text: string, params?: any[]): Promise<{ rows: T[] }> {
    return this.pool.query(text, params);
  }
}
