"""Atomic checkpoints for RF-grouped ZV scans. Append large BPM frames only once."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from PyQt6.QtCore import QLockFile
from Knobs.DRCorrection.core import serial


def encode(data):
    return json.dumps(serial(data), allow_nan=False, separators=(',', ':'))


@contextmanager
def open_zv_checkpoint(path, request=None):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    lock=QLockFile(str(path)+'.lock')
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise ValueError('This ZV checkpoint is already in use')
    try:
        if request is None and not path.is_file():
            raise ValueError('ZV checkpoint file is missing')
        if request is not None and path.exists():
            raise FileExistsError(path)
        db=sqlite3.connect(path)
        try:
            if request is not None:
                with db:
                    db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
                    db.execute('CREATE TABLE frames (idx INTEGER PRIMARY KEY, value TEXT NOT NULL)')
                    db.executemany('INSERT INTO metadata VALUES (?,?)',[
                        ('schema',encode('dr-zv-scan-1')),('request',encode(request)),('status',encode('running'))])
            archive=ZVCheckpoint(db)
            if archive.get('schema')!='dr-zv-scan-1' or archive.get('status')=='complete':
                raise ValueError('Select an unfinished vertical ZV checkpoint')
            yield archive
        finally:
            db.close()
    finally:
        lock.unlock()


class ZVCheckpoint:
    def __init__(self,db):
        self.db=db
        self.frame_count=db.execute('SELECT count(*) FROM frames').fetchone()[0]

    def get(self,key):
        row=self.db.execute('SELECT value FROM metadata WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None

    def frames(self):
        return [json.loads(v) for (v,) in self.db.execute('SELECT value FROM frames ORDER BY idx')]

    def commit(self,state,frames):
        with self.db:
            self.db.executemany('INSERT INTO frames VALUES (?,?)',
                                ((i,encode(frames[i])) for i in range(self.frame_count,len(frames))))
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('state',encode(state)))
        self.frame_count=len(frames)

    def status(self,value):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('status',encode(value)))
