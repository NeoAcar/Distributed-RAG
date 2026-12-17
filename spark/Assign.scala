// Spark schedules the same bounded Rust kernel once per corpus block.
// Only labels and timing metadata return to the driver.
import java.net.InetAddress
import java.nio.file.{Files,Paths,StandardOpenOption}
import java.security.MessageDigest
import org.apache.spark.sql.SparkSession

object Assign {
  val n = 8841823
  val block = 32768
  def sha(bytes:Array[Byte]):String=MessageDigest.getInstance("SHA-256").digest(bytes).map("%02x".format(_)).mkString
  def main(args:Array[String]): Unit = {
    val root=Paths.get(args(0)).toAbsolutePath.toString
    val centers=Paths.get(args(1)).toAbsolutePath.toString
    val dest=args(2)
    val expected=args(3).toInt
    val hash=sha(Files.readAllBytes(Paths.get(centers)))
    val t=System.nanoTime
    val spark=SparkSession.builder.appName("AssignFullCorpus").getOrCreate()
    val sc=spark.sparkContext
    sc.setLogLevel("ERROR")
    try {
      val ready=System.nanoTime
      val blocks=(0 until n by block).toVector
      val labels=sc.parallelize(blocks,blocks.size).map{ start=>
        val pb=new ProcessBuilder(root+"/target/release/distrag","label",root+"/data",centers,start.toString)
        pb.environment().put("RAYON_NUM_THREADS","1")
        pb.redirectError(ProcessBuilder.Redirect.INHERIT)
        val proc=pb.start()
        val bytes=proc.getInputStream.readAllBytes()
        require(proc.waitFor()==0 && bytes.length==math.min(block,n-start)*2)
        (start,InetAddress.getLocalHost.getHostName,bytes)
      }.collect().sortBy(_._1)
      val assigned=System.nanoTime
      val path=Paths.get(dest+".u16")
      val out=Files.newOutputStream(path,StandardOpenOption.CREATE_NEW)
      try {
        labels.zipWithIndex.foreach{case ((start,_,bytes),i) => require(start==i*block);out.write(bytes)}
      } finally out.close()
      require(Files.size(path)==n*2L)
      val written=System.nanoTime
      val counts=labels.groupBy(_._2).values.map(_.length).toSeq.sorted
      require(counts.size==expected,s"expected $expected hosts, got $counts")
      val json=s"""{"mode":"${if(sc.isLocal) "local" else "standalone"}","spark":"${spark.version}","hosts":${counts.size},"blocks_per_host":[${counts.mkString(",")}],"rows":$n,"startup_s":${(ready-t)/1e9},"assign_s":${(assigned-ready)/1e9},"save_s":${(written-assigned)/1e9},"centers_f32_sha256":"$hash","labels_sha256":"${sha(Files.readAllBytes(path))}"}"""
      Files.write(Paths.get(dest+".json"),(json+"\n").getBytes("UTF-8"),StandardOpenOption.CREATE_NEW)
      println(json)
    }finally spark.stop()
  }
}
