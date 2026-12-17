"""Lance un job Spark de /opt/jobs dans le conteneur vocal_spark_master."""
import docker

SPARK_CONTAINER = "vocal_spark_master"


def exec_spark(job, args=None, detach=False):
    container = docker.from_env().containers.get(SPARK_CONTAINER)
    if container.exec_run(["test", "-f", f"/opt/jobs/{job}"]).exit_code != 0:
        print(f"[skip] /opt/jobs/{job} absent")
        return
    cmd = ["spark-submit", "--conf", "spark.log.level=WARN", f"/opt/jobs/{job}"] + (args or [])
    if detach:
        container.exec_run(cmd, detach=True)
        print(f"[{job}] lancé en arrière-plan")
        return
    res = container.exec_run(cmd)
    print((res.output or b"").decode(errors="replace"))
    if res.exit_code != 0:
        raise RuntimeError(f"{job} a échoué (code {res.exit_code})")
