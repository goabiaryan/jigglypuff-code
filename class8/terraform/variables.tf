variable "region_name" {
  type        = string
  description = "Lambda region, for example us-west-1 or us-south-1."
  default     = "us-west-1"
}

variable "instance_type_name" {
  type        = string
  description = "Lambda instance type. gpu_1x_a10 is the provider example and has one GPU. The class 7 prefill/decode split wants two GPUs; set a 2x type that your account can actually launch."
  default     = "gpu_1x_a10"

  validation {
    condition     = length(var.instance_type_name) > 0
    error_message = "instance_type_name is required."
  }
}

variable "instance_name" {
  type    = string
  default = "jigglypuff-gateway"
}

variable "ssh_key_name" {
  type        = string
  description = "Name of an SSH key already on the Lambda account, or the name to create when create_ssh_key is true."
}

variable "create_ssh_key" {
  type        = bool
  description = "Upload ssh_public_key. Leave false and the instance uses an existing key. Never leave public_key empty: Lambda would generate a private key into Terraform state."
  default     = false
}

variable "ssh_public_key" {
  type        = string
  description = "OpenSSH public key. Required when create_ssh_key is true."
  default     = ""
  sensitive   = true
}

variable "ssh_private_key_path" {
  type        = string
  description = "Path on this laptop. Used in the ssh output and in the Ansible inventory. Not uploaded."
  default     = "~/.ssh/id_ed25519"
}

variable "file_system_names" {
  type        = list(string)
  description = "Optional Lambda filesystems to attach for model weights. Empty leaves the instance disk."
  default     = []
}

variable "node_count" {
  type    = number
  default = 1

  validation {
    condition     = var.node_count == 1
    error_message = "This gateway still binds hostPorts and the class 7 tree to one node. Launch one instance. Add agents after the gateway stops using hostPort."
  }
}
