output "instance_id" {
  description = "Pass this to terraform apply -replace when the GPU does not come back."
  value       = lambdalabs_instance.gpu.id
}

output "instance_name" {
  value = var.instance_name
}

output "public_ip" {
  value = lambdalabs_instance.gpu.ip
}

output "ssh" {
  value = "ssh -i ${var.ssh_private_key_path} ubuntu@${lambdalabs_instance.gpu.ip}"
}

output "replace" {
  value = "terraform apply -replace=lambdalabs_instance.gpu"
}
