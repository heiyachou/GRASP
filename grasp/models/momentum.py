import torch


def copy_student_to_teacher(student, teacher):


    teacher.load_state_dict(student.state_dict())


def freeze_teacher(teacher):


    for parameter in teacher.parameters():
        parameter.requires_grad = False


def momentum_update_teacher(student, teacher, momentum):


    with torch.no_grad():
        for student_parameter, teacher_parameter in zip(student.parameters(), teacher.parameters()):
            teacher_parameter.data.mul_(momentum)
            teacher_parameter.data.add_(student_parameter.data, alpha=1 - momentum)
