// Fixed partition order makes the seeded MLlib initialization reproducible across deployments.
import java.io.RandomAccessFile
import java.net.InetAddress
import java.nio.{ByteBuffer,ByteOrder}
import java.nio.file.{Files,Paths,StandardOpenOption}
import java.security.MessageDigest
import org.apache.spark.ml.clustering.KMeans
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.sql.SparkSession
import org.apache.spark.storage.StorageLevel

object Fit {
  val dim = 384
  val parts = 32
  val rows = 131072
  val per = rows / parts
  val lists = 1024
  def seconds(from: Long): Double = (System.nanoTime - from)/1e9
  def sha(bytes: Array[Byte]):String = MessageDigest.getInstance("SHA-256").digest(bytes).map("%02x".format(_)).mkString
  def main(args:Array[String]): Unit = {
    val input = Paths.get(args(0)).toAbsolutePath.toString
    val output = args(1)
    val expected = args(2).toInt
    require(Files.size(Paths.get(input)) == rows.toLong*dim*4)
    val sampleDigest=sha(Files.readAllBytes(Paths.get(input)))
    val started=System.nanoTime
    val spark=SparkSession.builder.appName("FullCorpusFit").getOrCreate()
    val sc=spark.sparkContext
    sc.setLogLevel("ERROR")
    try {
      import spark.implicits._
      val ready=System.nanoTime
      val sample=sc.parallelize(0 until parts,parts).flatMap { part =>
        val buf=ByteBuffer.allocate(per*dim*4).order(ByteOrder.LITTLE_ENDIAN)
        val f=new RandomAccessFile(input,"r")
        try { f.seek(part.toLong*buf.capacity); f.readFully(buf.array) } finally f.close()
        Iterator.tabulate(per)(i => Tuple1(Vectors.dense(Array.fill(dim)(buf.getFloat().toDouble))))
      }.toDF("features").persist(StorageLevel.MEMORY_ONLY)
      require(sample.count()==rows)
      val hosts=sample.rdd.mapPartitions(_=>Iterator(InetAddress.getLocalHost.getHostName)).distinct().collect()
      require(hosts.length==expected,s"expected $expected hosts, saw "+hosts.mkString(","))
      val read=seconds(ready)
      val estimator=new KMeans().setK(lists).setMaxIter(12).setTol(0.0).setSeed(411L)
        .setInitMode("random").setSolver("block").setMaxBlockSizeInMB(4.0)
      val t=System.nanoTime
      val model=estimator.fit(sample)
      val fit=seconds(t)
      val centers=ByteBuffer.allocate(lists*dim*4).order(ByteOrder.LITTLE_ENDIAN)
      model.clusterCenters.foreach(c=>c.toArray.foreach(d=>centers.putFloat(d.toFloat)))
      require(!centers.hasRemaining)
      val summary=model.summary
      val digest=sha(centers.array)
      val startup=(ready-started)/1e9
      val json=s"""{"mode":"${if(sc.isLocal) "local" else "standalone"}","spark":"${spark.version}","hosts":${hosts.length},"cores":${sc.defaultParallelism},"corpus_rows":8841823,"sample":$rows,"dimensions":$dim,"partitions":$parts,"lists":$lists,"seed":411,"solver":"block","init":"random","iterations":${summary.numIter},"training_cost":${summary.trainingCost},"startup_s":$startup,"prepare_s":$read,"fit_s":$fit,"sample_sha256":"$sampleDigest","centers_f32_sha256":"$digest"}"""
      Files.write(Paths.get(output+".f32"),centers.array,StandardOpenOption.CREATE_NEW)
      Files.write(Paths.get(output+".json"),(json+"\n").getBytes("UTF-8"),StandardOpenOption.CREATE_NEW)
      println(json)
    } finally spark.stop()
  }
}
