import { Controller, Get, Param, Query, NotFoundException } from '@nestjs/common';
import { TranscriptsService } from './transcripts.service';

@Controller('transcripts')
export class TranscriptsController {
  constructor(private readonly svc: TranscriptsService) {}

  // GET /transcripts?userId=...
  @Get()
  async list(
    @Query('userId') userId: string,
    @Query('limit') limit = '20',
    @Query('offset') offset = '0',
  ) {
    const lim = Math.min(parseInt(limit, 10) || 20, 100);
    const off = parseInt(offset, 10) || 0;
    return this.svc.listByUser(userId, lim, off);
  }

  // GET /transcripts/:id?userId=...
  @Get(':id')
  async getOne(@Param('id') id: string, @Query('userId') userId: string) {
    const row = await this.svc.getByIdForUser(id, userId);
    if (!row) throw new NotFoundException('Transcript not found');
    return row;
  }
}
