export type JobPayload = {
  jobId: string;
  userId: string;
  s3Key: string;
  language?: string;
  pipeline?: ("diarize"|"transcribe"|"summarize")[];
  callback?: { type:"firebase"|"webhook"; url?: string; path?: string };
};

export type JobResult = {
  jobId: string;
  status: "completed"|"failed";
  error?: string;
  transcript?: string;
  summary?: string;
  speakers?: Array<{ id: string; name?: string }>;
  segments?: Array<{ start:number; end:number; text:string; speakerId?:string }>;
};
