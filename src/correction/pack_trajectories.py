"""Pack the little-endian arrays written by export_trajectories.jl."""
import io, csv, sys, zipfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(root/'data/01_corrected/results.zip') as archive:
    for label in ('warm','cold'):
        rows=list(csv.DictReader(io.StringIO(archive.read('noise_'+label+'.csv').decode())))
        x=np.fromfile(Path(sys.argv[1])/(label+'.bin'),dtype='<f8').reshape(len(rows),2,300)
        np.savez_compressed(dest/(label+'.npz'),ra=x[:,0],raro=x[:,1],
            **{name:np.array([cast(row[col]) for row in rows]) for name,col,cast in
               [('instance','i',int),('depth','p',int),('model','model',str),('scale','scale',float),('pulse_sha256','sha256',str)]})
