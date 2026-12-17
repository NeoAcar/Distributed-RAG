# Source from /srv/ivf on each node.
export PATH="/srv/ivf/venv/bin:$PATH"
export PYSPARK_PYTHON=/srv/ivf/venv/bin/python
export PYTHONPATH=/srv/ivf
export SPARK_HOME=/srv/ivf/venv/lib/python3.11/site-packages/pyspark
export SPARK_LOCAL_IP=$(hostname -I | awk '{print $1}')
export SPARK_MASTER_HOST=10.83.0.10
export SPARK_DAEMON_MEMORY=512m
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYSPARK_SUBMIT_ARGS="--driver-memory 5g --executor-memory 5g --conf spark.executor.cores=2 --conf spark.driver.host=$SPARK_LOCAL_IP --conf spark.executorEnv.PYTHONPATH=/srv/ivf --conf spark.cores.max=${CORES:-4} pyspark-shell"
