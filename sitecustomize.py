import pyarrow.parquet as pq
import sys
import types
import numpy as np

# Patch pyarrow.filesystem
try:
    import pyarrow.filesystem
except ImportError:
    import pyarrow
    fs_module = types.ModuleType("pyarrow.filesystem")
    try:
        from pyarrow.fs import LocalFileSystem
        fs_module.LocalFileSystem = LocalFileSystem
    except ImportError:
        class LocalFileSystem: pass
        fs_module.LocalFileSystem = LocalFileSystem
    pyarrow.filesystem = fs_module
    sys.modules["pyarrow.filesystem"] = fs_module

# Patch pyarrow.hdfs
try:
    import pyarrow.hdfs
except ImportError:
    import pyarrow
    hdfs_module = types.ModuleType("pyarrow.hdfs")
    class HadoopFileSystem: pass
    hdfs_module.HadoopFileSystem = HadoopFileSystem
    pyarrow.hdfs = hdfs_module
    sys.modules["pyarrow.hdfs"] = hdfs_module

# Patch ParquetDataset to use legacy API
original_ParquetDataset = pq.ParquetDataset
def patched_ParquetDataset(*args, **kwargs):
    kwargs["use_legacy_dataset"] = True
    return original_ParquetDataset(*args, **kwargs)
pq.ParquetDataset = patched_ParquetDataset

# Patch pyspark.serializers
try:
    import pyspark.serializers
    if not hasattr(pyspark.serializers, "_restore"):
        def _restore(name, doc, value): return value
        pyspark.serializers._restore = _restore
except ImportError:
    pass

class FieldWrapper:
    def __init__(self, f, name=None):
        self._f = f
        if isinstance(f, tuple):
            self.numpy_dtype = f[1]
            self.shape = f[2]
            self.name = f[0]
        elif hasattr(f, "type"):
             self.numpy_dtype = f.type.to_pandas_dtype()
             self.name = name if name else getattr(f, "name", None)
        else:
             self.numpy_dtype = np.float64 # Fallback
             self.name = name if name else getattr(f, "name", None)

    def __getattr__(self, name):
        if name == "shape": return self.shape
        if name == "numpy_dtype": return self.numpy_dtype
        return getattr(self._f, name)
    
    def __repr__(self):
        return f"FieldWrapper({self._f})"

# Patch petastorm to fix tuple fields
try:
    import petastorm.etl.dataset_metadata as petastorm_meta
    original_infer = petastorm_meta.infer_or_load_unischema
    
    def patched_infer(*args, **kwargs):
        from petastorm.unischema import Unischema
        schema = original_infer(*args, **kwargs)
        # print(f"Schema fields type: {type(schema.fields)}")
        new_fields = []
        for field_name, field in schema.fields.items():
            if not hasattr(field, "numpy_dtype"):
                # print(f"Replacing {field_name} (type {type(field)}) with FieldWrapper")
                field = FieldWrapper(field, name=field_name)
                # print(f"New type: {type(field)}")
            new_fields.append(field)
        return Unischema(schema._name, new_fields)
    petastorm_meta.infer_or_load_unischema = patched_infer
except ImportError:
    pass

# Patch torch.optim.lr_scheduler to fix pytorch-lightning 1.7 compatibility
try:
    import torch.optim.lr_scheduler
    if hasattr(torch.optim.lr_scheduler, "LRScheduler"):
        torch.optim.lr_scheduler._LRScheduler = torch.optim.lr_scheduler.LRScheduler
except ImportError:
    pass
